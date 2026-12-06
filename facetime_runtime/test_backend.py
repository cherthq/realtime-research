import asyncio
from contextvars import ContextVar
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
import time

import jwt
import pytest
from livekit import rtc

from facetime_runtime.backend import Backend, gpu_released, public_livekit_url
from facetime_runtime.test_owner import call
from realtime.config import Settings


def fixture():
    settings = Settings(
        livekit_url="wss://rtc.example.com",
        livekit_api_key="test-key",
        livekit_api_secret="test-only-secret-32-characters-long",
        session_limit_seconds=600,
    )
    voice = NS(closed=False, failure=None, ws=NS(state=NS(name="OPEN")), tasks=[])
    worker = NS(
        voice=voice,
        room_name="owned-room",
        publish_video=True,
        caller_video_enabled=True,
        video_max_bitrate=1600000,
        closed=False,
        error=None,
        expected_gpu=None,
    )
    session = NS(id="session", created=time.monotonic(), ended=False, worker=worker)
    config = NS(
        avatar_id="ref01",
        trial_request=ContextVar("trial", default=False),
        call_source=ContextVar("source", default="web"),
        character_selection=ContextVar("character", default=None),
    )
    manager = NS(
        active=None,
        sessions={session.id: session},
        gpu_pool=NS(snapshot=lambda: {"loaded": True}, owner=None),
    )
    voices = NS(
        resolve_for_call=AsyncMock(
            return_value={"profile": {"provider": "gpt-live-1.1"}}
        )
    )
    backend = Backend(manager, voices, config, settings, readiness=AsyncMock())
    return backend, session


@pytest.mark.parametrize("video", [True, False])
def test_prepare_binds_before_start_pins_call_context_and_limits_grants(video):
    async def run():
        backend, s = fixture()
        bindings = []
        config = backend.configuration

        async def create(avatar, voice, model, *, on_reserved):
            assert config.trial_request.get() and config.call_source.get() == "facetime"
            assert config.character_selection.get() == {
                "character": "maya",
                "line": "line",
            }
            on_reserved(s)
            assert bindings and bindings[0]["session_id"] == s.id
            assert s.worker.publish_video is video
            assert s.worker.caller_video_enabled is (
                video and backend.settings.camera_vision
            )
            assert s.worker.video_max_bitrate == 260000
            return s

        backend.manager.create = create
        c = call(character_id="maya", video_profile="constrained")
        c["media"]["video"] = video
        c["maximum_session_expires_at"] = int(time.time() * 1000) + 303123
        await backend.prepare(c, bindings.append)
        assert (
            not config.trial_request.get()
            and config.call_source.get() == "web"
            and config.character_selection.get() is None
        )
        backend.readiness.assert_awaited_once_with(s, video)
        binding = bindings[0]
        assert (
            binding["expires_at"] % 1000 == 0
            and binding["expires_at"] <= c["maximum_session_expires_at"]
        )
        response = await backend.describe(binding)
        claims = jwt.decode(
            response["participant_token"],
            backend.settings.livekit_api_secret.get_secret_value(),
            algorithms=["HS256"],
        )
        assert claims["sub"] == "browser" and claims["video"]["room"] == "owned-room"
        assert claims["exp"] * 1000 >= response["session_expires_at"]
        assert claims["video"]["canPublishSources"] == (
            ["microphone", "camera"] if video else ["microphone"]
        )
        assert claims["video"]["canPublish"] and claims["video"]["canSubscribe"]
        assert response["remote_participant_identity"] == "avatar"
        s.worker.voice.failure = "broken"
        with pytest.raises(RuntimeError, match="no longer ready"):
            await backend.describe(binding)

    asyncio.run(run())


def test_context_is_reset_after_cancelled_start():
    async def run():
        backend, _ = fixture()
        backend.manager.create = AsyncMock(side_effect=asyncio.CancelledError())
        with pytest.raises(asyncio.CancelledError):
            await backend.prepare(call(), lambda b: None)
        assert backend.configuration.call_source.get() == "web"
        assert not backend.configuration.trial_request.get()

    asyncio.run(run())


@pytest.mark.parametrize(
    "url",
    [
        "ws://rtc.example.com",
        "wss://user:secret@rtc.example.com",
        "wss://rtc.example.com:7880",
        "wss://rtc.example.com/#token",
        "wss:///missing",
    ],
)
def test_invalid_room_urls_are_rejected(url):
    with pytest.raises((RuntimeError, ValueError)):
        public_livekit_url(url)


def test_cleanup_does_not_trust_ended_flags_and_retries_only_bound_resources():
    async def run():
        backend, s = fixture()
        w = s.worker
        w.closed = True
        w.status = "ended"
        s.ended = True
        w.mic_tasks = set()
        w.room = NS(
            connection_state=rtc.ConnectionState.CONN_DISCONNECTED,
            disconnect=AsyncMock(),
        )
        w.voice.closed = True
        w.voice.ws.state.name = "CLOSED"
        w.voice.ws.close = AsyncMock()
        w.gpu = NS(
            closed=True, process=NS(returncode=None), session_id=s.id, close=AsyncMock()
        )
        backend.manager.close = AsyncMock(
            side_effect=RuntimeError("earlier cleanup failure")
        )
        service = NS(
            room=NS(
                list_rooms=AsyncMock(side_effect=[NS(rooms=["owned"]), NS(rooms=[])]),
                delete_room=AsyncMock(),
            )
        )

        class Client:
            async def __aenter__(self):
                return service

            async def __aexit__(self, *_):
                pass

        backend.service = lambda: Client()
        binding = dict(session_id=s.id, session_ref="avatar:" + s.id, room=w.room_name)
        assert not await backend.cleanup(
            binding
        )  # process still alive despite closed flag
        service.room.list_rooms.assert_not_awaited()
        w.gpu.process.returncode = 0
        assert await backend.cleanup(binding)
        assert service.room.delete_room.await_args.args[0].room == "owned-room"
        assert all(
            list(args.args[0].names) == ["owned-room"]
            for args in service.room.list_rooms.await_args_list
        )
        assert not await backend.recover({"session_id": "lost-owner"})

    asyncio.run(run())


def test_gpu_receipt_distinguishes_session_ack_and_process_exit():
    gpu = NS(closed=False, session_id="session", process=NS(returncode=None))
    w = NS(gpu=gpu)
    assert not gpu_released(w, "session")
    gpu.session_id = None
    assert gpu_released(w, "session")
    gpu.closed = True
    assert not gpu_released(w, "session")
    gpu.process.returncode = -9
    assert gpu_released(w, "session")


def test_preparation_health_respects_existing_renderer_lease():
    async def run():
        backend, _ = fixture()
        assert await backend.available()
        backend.manager.gpu_pool.owner = "image-preparation"
        assert not await backend.available()
        assert backend.manager.gpu_pool.owner == "image-preparation"

    asyncio.run(run())
