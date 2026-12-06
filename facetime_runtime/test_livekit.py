"""Opt-in CPU-only room rehearsal. No GPU, speech provider or real FaceTime call.

Uses explicitly supplied LIVEKIT_* credentials and real WebRTC. Do not enable
on the public server process. Synthetic voice/model owners are named as such.
"""

import asyncio
from contextvars import ContextVar
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
import time

import numpy as np
from PIL import Image
import pytest
from livekit import api, rtc

from facetime_runtime.backend import Backend
from facetime_runtime.owner import Owner, Store
from facetime_runtime.test_owner import call
from realtime.config import Settings
from realtime.worker import DemoWorker


pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_BYOR_LIVEKIT_TESTS") != "1",
    reason="Requires explicit opt-in and isolated LiveKit credentials; no GPU/provider used",
)


class SyntheticVoice:
    def __init__(self):
        self.closed = False
        self.failure = None
        self.tasks = []
        self.samples = 0
        self.ws = NS(state=NS(name="OPEN"), close=self.close)

    async def start(self):
        pass

    async def close(self):
        self.closed = True
        self.ws.state.name = "CLOSED"

    def microphone(self, pcm):
        self.samples += len(pcm) // 2


class SyntheticWorker(DemoWorker):
    def __init__(self, sid, avatar, settings, catalog, **_):
        # Exercise actual media, camera and teardown code, never renderer/API
        # startup. The fixture is visibly diagnostic, not avatar generation.
        super().__init__(
            sid, avatar, settings, catalog, voice_selection=None, model_id="mock"
        )
        self.voice = SyntheticVoice()
        self.room_name = "byor-screen-" + sid

    def snapshot(self):
        return {"state": self.status, "synthetic": True, "frames": self.frames}


async def eventually(predicate, timeout=5):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.02)


@pytest.mark.parametrize(
    "video,profile", [(True, "standard"), (True, "constrained"), (False, "standard")]
)
def test_owned_room_media_and_camera_lifecycle(monkeypatch, tmp_path, video, profile):
    async def run():
        settings = Settings(
            livekit_url=os.environ["LIVEKIT_URL"],
            livekit_browser_url=os.environ["LIVEKIT_URL"],
            livekit_api_key=os.environ["LIVEKIT_API_KEY"],
            livekit_api_secret=os.environ["LIVEKIT_API_SECRET"],
            camera_vision=True,
        )
        picture = tmp_path / "synthetic.png"
        pixels = np.zeros((480, 640, 3), np.uint8)
        pixels[:240] = [25, 90, 180]
        pixels[240:] = [220, 180, 40]
        Image.fromarray(pixels).save(picture)
        catalog = NS(image=lambda _: picture, portraits={"fixture": {}})
        serving = importlib.import_module("realtime.app")
        monkeypatch.setattr(serving, "DemoWorker", SyntheticWorker)
        monkeypatch.setattr(serving, "ROOT", tmp_path)
        manager = serving.SessionManager(settings, catalog)
        # Real manager's single-slot lock, but no GPU claim or process exists.
        manager.gpu_pool = NS(snapshot=lambda: {"loaded": True}, owner=None)
        config = NS(
            avatar_id="fixture",
            trial_request=ContextVar("trial", default=False),
            call_source=ContextVar("source", default="web"),
            character_selection=ContextVar("character", default=None),
        )
        backend = Backend(
            manager,
            NS(
                resolve_for_call=AsyncMock(
                    return_value={"profile": {"provider": "synthetic"}}
                )
            ),
            config,
            settings,
        )
        owner = Owner(Store(tmp_path / "owner"), backend)
        manager.admission_guard = owner.check_admission
        bridge = rtc.Room()
        readers = []
        received = {"audio": 0, "video": 0, "dimensions": set()}
        mic = None
        camera = None
        publisher = None
        session = None
        reference = None

        async def read(track):
            is_video = track.kind == rtc.TrackKind.KIND_VIDEO
            stream = (
                rtc.VideoStream(track)
                if is_video
                else rtc.AudioStream(track, sample_rate=48000, num_channels=1)
            )
            try:
                async for event in stream:
                    received["video" if is_video else "audio"] += 1
                    if is_video:
                        received["dimensions"].add(
                            (event.frame.width, event.frame.height)
                        )
            finally:
                await stream.aclose()

        @bridge.on("track_subscribed")
        def subscribed(track, pub, participant):
            if participant.identity == "avatar":
                readers.append(asyncio.create_task(read(track)))

        async def publish():
            samples = (
                (np.sin(np.arange(960) * 2 * np.pi * 440 / 48000) * 3000)
                .astype(np.int16)
                .tobytes()
            )
            while True:
                await mic.capture_frame(rtc.AudioFrame(samples, 48000, 1, 960))
                if camera is not None:
                    camera.capture_frame(
                        rtc.VideoFrame(
                            640, 480, rtc.VideoBufferType.RGB24, pixels.tobytes()
                        )
                    )
                await asyncio.sleep(0.02)

        c = call(video_profile=profile)
        c["media"]["video"] = video
        started = time.monotonic()
        outcome = {
            "video": video,
            "profile": profile,
            "scope": "synthetic CPU media, not avatar/voice or FaceTime",
        }
        try:
            decision = await owner.prepare(c, remaining_ms=3500)
            outcome["prepare_ms"] = (time.monotonic() - started) * 1000
            outcome["action"] = decision["action"]
            assert decision["action"] == "accept", (
                "Synthetic preparation did not meet the 3.5-second screen"
            )
            reference = decision["session_ref"]
            session = manager.sessions[reference.removeprefix("avatar:")]
            assert session.worker.publish_video is video
            await bridge.connect(
                decision["livekit_url"],
                decision["participant_token"],
                rtc.RoomOptions(auto_subscribe=True),
            )
            mic = rtc.AudioSource(48000, 1, queue_size_ms=100)
            await bridge.local_participant.publish_track(
                rtc.LocalAudioTrack.create_audio_track("fixture-mic", mic),
                rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE),
            )
            if video:
                camera = rtc.VideoSource(640, 480)
                pub = await bridge.local_participant.publish_track(
                    rtc.LocalVideoTrack.create_video_track("fixture-camera", camera),
                    rtc.TrackPublishOptions(
                        source=rtc.TrackSource.SOURCE_CAMERA, simulcast=False
                    ),
                )
            publisher = asyncio.create_task(publish())
            await eventually(
                lambda: received["audio"] >= 5
                and session.worker.voice.samples > 0
                and (not video or received["video"] >= 2)
            )
            if video:
                await eventually(lambda: session.worker.camera.frame is not None)
                assert await session.worker.camera.snapshot()
                await bridge.local_participant.unpublish_track(pub.sid)
                await eventually(lambda: session.worker.camera.frame is None)
                # Republish with a new track SID; an old snapshot must not survive.
                await bridge.local_participant.publish_track(
                    rtc.LocalVideoTrack.create_video_track(
                        "fixture-camera-return", camera
                    ),
                    rtc.TrackPublishOptions(
                        source=rtc.TrackSource.SOURCE_CAMERA, simulcast=False
                    ),
                )
                await eventually(lambda: session.worker.camera.frame is not None)
                assert session.worker.camera.track_sid != pub.sid
                assert received["dimensions"] == {(640, 480)}
            else:
                assert received["video"] == 0 and session.worker.camera.frame is None
            active = await owner.recover(
                c, {"acceptance": "accept", "session_ref": reference}
            )
            assert (
                active["settled"]
                and active["cleanup"] == "pending"
                and not session.ended
            )
            event = {"event_id": "terminal", "transition": "ended"}
            assert (await owner.lifecycle(c, event, {"session_ref": reference}))[
                "acknowledged"
            ]
            recovered = await owner.recover(
                c, {"session_ref": reference, "authoritative_terminal": True}
            )
            assert recovered["cleanup"] == "clean" and recovered["settled"]
            assert manager.active is None and session.worker.closed
            async with backend.service() as service:
                assert not (
                    await service.room.list_rooms(
                        api.ListRoomsRequest(names=[session.worker.room_name])
                    )
                ).rooms
            outcome.update(
                audio_frames=received["audio"],
                video_frames=received["video"],
                caller_samples=session.worker.voice.samples,
                camera_return_verified=video,
                cleanup="verified",
            )
        finally:
            if publisher:
                publisher.cancel()
                await asyncio.gather(publisher, return_exceptions=True)
            for reader in readers:
                reader.cancel()
            await asyncio.gather(*readers, return_exceptions=True)
            await bridge.disconnect()
            if mic:
                await mic.aclose()
            if camera:
                await camera.aclose()
            await owner.close()
            outcome.update(
                audio_frames=received["audio"],
                video_frames=received["video"],
                received_dimensions=sorted(received["dimensions"]),
            )
            if session:
                async with backend.service() as service:
                    remaining = await service.room.list_rooms(
                        api.ListRoomsRequest(names=[session.worker.room_name])
                    )
                outcome["final_room_absent"] = not remaining.rooms
            if output := os.environ.get("BYOR_SCREEN_OUTPUT"):
                target = Path(output)
                target.mkdir(parents=True, exist_ok=True)
                (target / f"{profile}-{'video' if video else 'audio'}.json").write_text(
                    json.dumps(outcome, indent=2) + "\n"
                )

    asyncio.run(run())
