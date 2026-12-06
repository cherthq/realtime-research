"""Connect the BYOR owner to the existing in-process demo manager.

No independent admission pool and no HTTP loopback start. Readiness observes
decoded media once; the real Chert bridge then subscribes directly to the room.
"""

from __future__ import annotations

import asyncio
from contextlib import aclosing
from datetime import timedelta
import math
import hashlib
import os
import time
from urllib.parse import urlsplit

import numpy as np
from livekit import api, rtc
from . import processes


def rtc_disconnected(room):
    return room.connection_state == rtc.ConnectionState.CONN_DISCONNECTED


def voice_healthy(voice):
    ws = getattr(voice, "ws", None)
    return (
        voice is not None
        and not voice.closed
        and not voice.failure
        and ws is not None
        and getattr(ws.state, "name", None) == "OPEN"
    )


def gpu_released(worker, session_id):
    gpu = getattr(worker, "gpu", None)
    if gpu is None:
        return True  # preparation failed before acquiring a renderer
    if not gpu.closed:
        return gpu.session_id != session_id  # acknowledged close_session
    # closed=True is set before process teardown. It is not an exit receipt.
    process = gpu.process
    return process is None or process.returncode is not None


def public_livekit_url(url):
    parsed = urlsplit(url)
    if (
        parsed.scheme != "wss"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
        or parsed.port not in (None, 443)
    ):
        raise RuntimeError(
            "BYOR requires a public WSS URL on port 443 without credentials or fragment"
        )
    return url


class Backend:
    def __init__(self, manager, voices, configuration, settings, *, readiness=None):
        self.manager, self.voices, self.configuration, self.settings = (
            manager,
            voices,
            configuration,
            settings,
        )
        self.readiness = readiness or self.observe_media

    async def available(self):
        return (
            self.manager.active is None
            and self.manager.gpu_pool.owner is None
            and self.manager.gpu_pool.snapshot()["loaded"]
        )

    def room_authority(self):
        value = (
            self.settings.livekit_url.rstrip("/") + "\n" + self.settings.livekit_api_key
        )
        return hashlib.sha256(value.encode()).hexdigest()

    def recovery_plan(self):
        resident = getattr(self.manager.gpu_pool, "worker", None)
        if resident is None:
            return None  # synthetic boundary or no resident renderer
        if (
            resident.closed
            or resident.process is None
            or resident.process.returncode is not None
        ):
            raise RuntimeError("Resident renderer is unavailable")
        if not processes.supported():
            return None  # unsupported hosts stay quarantined on restart
        application = processes.capture(os.getpid())
        renderer = processes.capture(resident.process.pid)
        if renderer["ppid"] != application["pid"]:
            raise RuntimeError("Resident renderer is not owned by this application")
        return dict(
            version=1,
            application=application,
            renderer=renderer,
            authority=self.room_authority(),
        )

    async def prepare(self, call, bind, *, recovery_plan=None):
        # Keep the existing character/prompt/voice pinning path, including a
        # per-line default. These ContextVars are copied into worker startup.
        config = self.configuration
        tokens = [
            (config.trial_request, config.trial_request.set(True)),
            (config.call_source, config.call_source.set("facetime")),
            (
                config.character_selection,
                config.character_selection.set(
                    {"character": call.get("character_id"), "line": call["line_id"]}
                ),
            ),
        ]

        def reserved(session):
            worker = session.worker
            if not all(
                hasattr(worker, k)
                for k in (
                    "publish_video",
                    "caller_video_enabled",
                    "video_max_bitrate",
                    "expected_gpu",
                )
            ):
                raise RuntimeError("BYOR requires the current worker media contract")
            resident = getattr(self.manager.gpu_pool, "worker", None)
            if recovery_plan is not None and recovery_plan != self.recovery_plan():
                raise RuntimeError(
                    "Journal-bound process ownership changed before reservation"
                )
            worker.expected_gpu = resident
            expires = int(
                time.time() * 1000
                + (
                    self.settings.session_limit_seconds
                    - (time.monotonic() - session.created)
                )
                * 1000
            )
            # LiveKit JWT exp has second precision. Never promise a session
            # lifetime extending beyond the actual bridge credential.
            expires = min(expires, call["maximum_session_expires_at"]) // 1000 * 1000
            bind(
                dict(
                    session_ref="avatar:" + session.id,
                    session_id=session.id,
                    room=worker.room_name,
                    expires_at=expires,
                    video=call["media"]["video"],
                )
            )
            worker.publish_video = call["media"]["video"]
            worker.caller_video_enabled = (
                worker.publish_video and self.settings.camera_vision
            )
            worker.video_max_bitrate = (
                260000 if call.get("video_profile") == "constrained" else 1600000
            )

        try:
            selected = await self.voices.resolve_for_call(config.avatar_id)
            session = await self.manager.create(
                config.avatar_id, selected, "avatarforever", on_reserved=reserved
            )
            if session.ended or not voice_healthy(session.worker.voice):
                raise RuntimeError("Voice session is not ready")
            await self.readiness(session, call["media"]["video"])
        finally:
            for var, token in reversed(tokens):
                var.reset(token)

    def _session(self, binding):
        sid = binding["session_id"]
        session = self.manager.sessions.get(sid)
        if (
            session is None
            or session.worker.room_name != binding["room"]
            or binding["session_ref"] != "avatar:" + sid
        ):
            raise RuntimeError("Owned session is unavailable")
        return session

    def _token(self, room, identity, expires, *, subscribe_only=False, video=True):
        seconds = (expires - time.time() * 1000) / 1000
        if seconds <= 0 or seconds > 7200:
            raise RuntimeError("Invalid session lifetime")
        # The SDK uses datetime.now() and floors JWT exp to seconds. Leave one
        # second for cross-clock rounding; application expiry remains exact.
        ttl = min(7200, math.ceil(seconds) + 1)
        return (
            api.AccessToken(
                self.settings.livekit_api_key,
                self.settings.livekit_api_secret.get_secret_value(),
            )
            .with_identity(identity)
            .with_ttl(timedelta(seconds=ttl))
            .with_grants(
                api.VideoGrants(
                    room_join=True,
                    room=room,
                    can_publish=not subscribe_only,
                    can_subscribe=True,
                    can_publish_data=False,
                    can_publish_sources=[]
                    if subscribe_only
                    else ["microphone", "camera"]
                    if video
                    else ["microphone"],
                )
            )
            .to_jwt()
        )

    async def describe(self, binding):
        session = self._session(binding)
        if (
            session.ended
            or session.worker.closed
            or session.worker.error
            or not voice_healthy(session.worker.voice)
        ):
            raise RuntimeError("Session no longer ready")
        url = public_livekit_url(
            self.settings.livekit_browser_url or self.settings.livekit_url
        )
        return dict(
            action="accept",
            ready=True,
            session_ref=binding["session_ref"],
            session_expires_at=binding["expires_at"],
            livekit_url=url,
            participant_token=self._token(
                binding["room"],
                "browser",
                binding["expires_at"],
                video=binding["video"],
            ),
            remote_participant_identity="avatar",
        )

    def service(self):
        return api.LiveKitAPI(
            self.settings.livekit_url.replace("wss://", "https://").replace(
                "ws://", "http://"
            ),
            self.settings.livekit_api_key,
            self.settings.livekit_api_secret.get_secret_value(),
        )

    async def observe_media(self, session, video):
        room = rtc.Room()
        tasks = []
        failures = []
        audio_ready = asyncio.Event()
        video_ready = asyncio.Event()
        if not video:
            video_ready.set()

        async def read(track):
            is_video = track.kind == rtc.TrackKind.KIND_VIDEO
            stream = (
                rtc.VideoStream(track, format=rtc.VideoBufferType.I420)
                if is_video
                else rtc.AudioStream(
                    track, sample_rate=48000, num_channels=1, frame_size_ms=20
                )
            )
            count = 0
            try:
                async with aclosing(stream):
                    async for event in stream:
                        if is_video:
                            frame = event.frame
                            pixels = np.frombuffer(
                                frame.data,
                                dtype=np.uint8,
                                count=frame.width * frame.height,
                            )
                            if pixels.size and float(pixels.std()) > 2:
                                count += 1
                                if count >= 2:
                                    video_ready.set()
                                    return
                        elif event.frame.samples_per_channel > 0:
                            # Caller-first silence is valid PCM, not a greeting.
                            audio_ready.set()
                            return
            except Exception as e:
                failures.append(type(e).__name__)
                audio_ready.set()
                video_ready.set()

        @room.on("track_subscribed")
        def subscribed(track, pub, participant):
            if (
                participant.identity == "avatar"
                and not pub.muted
                and (track.kind == rtc.TrackKind.KIND_AUDIO or video)
            ):
                tasks.append(asyncio.create_task(read(track)))

        try:
            await room.connect(
                self.settings.livekit_url,
                self._token(
                    session.worker.room_name,
                    "byor-readiness-" + session.id,
                    time.time() * 1000 + 20000,
                    subscribe_only=True,
                ),
                rtc.RoomOptions(auto_subscribe=True),
            )
            await asyncio.gather(audio_ready.wait(), video_ready.wait())
            if failures:
                raise RuntimeError("Decoded media readiness failed")
            async with self.service() as client:
                participants = await client.room.list_participants(
                    api.ListParticipantsRequest(room=session.worker.room_name)
                )
            audio = [
                (p.identity, t)
                for p in participants.participants
                for t in p.tracks
                if t.type == api.TrackType.AUDIO
            ]
            if len(audio) != 1 or audio[0][0] != "avatar" or audio[0][1].muted:
                raise RuntimeError("Expected exactly one avatar audio publisher")
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await room.disconnect()

    async def cleanup(self, binding):
        session = self._session(binding)
        try:
            await self.manager.close(session, "facetime_byor_ended")
        except Exception:
            pass
        w = session.worker
        voice = w.voice
        if not w.closed:
            return False
        # Retry specific owned transports even when a previous close future
        # cached an exception. Never reset flags or report success optimistically.
        recorder = getattr(w, "call_recorder", None)
        retry = [w.room.disconnect]
        if getattr(voice, "ws", None) is not None:
            retry.append(voice.ws.close)
        if recorder is not None:
            retry.append(recorder.room.disconnect)
        if self.manager.gpu_pool.owner == session.id:
            retry.append(lambda: self.manager.gpu_pool.release(session.id))
        gpu = getattr(w, "gpu", None)
        if gpu is not None and gpu.closed and not gpu_released(w, session.id):
            retry.append(gpu.close)
        for release in retry:
            try:
                async with asyncio.timeout(3):
                    await release()
            except Exception:
                pass
        tasks = [
            getattr(w, k, None)
            for k in (
                "startup_task",
                "media_task",
                "generate_task",
                "control_task",
                "caption_task",
            )
        ]
        tasks.extend(w.mic_tasks)
        tasks.extend(getattr(voice, "tasks", []))
        ws = getattr(voice, "ws", None)
        # The generic worker suppresses some teardown failures. Inspect the
        # actual transport/task state instead of treating ended=True as proof.
        stopped = (
            w.closed
            and w.status == "ended"
            and all(t is None or t.done() for t in tasks)
            and self.manager.gpu_pool.owner != session.id
            and gpu_released(w, session.id)
            and rtc_disconnected(w.room)
            and (voice is None or voice.closed)
            and (ws is None or getattr(ws.state, "name", None) == "CLOSED")
            and (recorder is None or rtc_disconnected(recorder.room))
        )
        if not stopped:
            return False
        async with self.service() as client:
            # Retry only this journal-bound room, never room-prefix deletion.
            existing = await client.room.list_rooms(
                api.ListRoomsRequest(names=[binding["room"]])
            )
            if existing.rooms:
                await client.room.delete_room(
                    api.DeleteRoomRequest(room=binding["room"])
                )
            remaining = await client.room.list_rooms(
                api.ListRoomsRequest(names=[binding["room"]])
            )
        return not remaining.rooms

    async def recover(self, binding, *, recovery_plan=None):
        if binding and binding.get("session_id") in self.manager.sessions:
            return await self.cleanup(binding)
        if (
            not isinstance(recovery_plan, dict)
            or recovery_plan.get("version") != 1
            or recovery_plan.get("authority") != self.room_authority()
        ):
            return False
        # Only a proven dead former application can lose its renderer. The
        # durable plan precedes even session reservation, covering pre-bind
        # crashes without guessing that a missing local session is clean.
        if not await processes.retire_renderer(recovery_plan):
            return False
        if binding is None:
            return True  # durable bind precedes room/voice effects
        if (
            binding.get("session_ref") != "avatar:" + str(binding.get("session_id"))
            or not isinstance(binding.get("room"), str)
            or not binding["room"]
        ):
            return False
        async with self.service() as client:
            existing = await client.room.list_rooms(
                api.ListRoomsRequest(names=[binding["room"]])
            )
            if existing.rooms:
                await client.room.delete_room(
                    api.DeleteRoomRequest(room=binding["room"])
                )
            remaining = await client.room.list_rooms(
                api.ListRoomsRequest(names=[binding["room"]])
            )
        return not remaining.rooms
