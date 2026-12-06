import asyncio
from contextvars import ContextVar
from types import SimpleNamespace as Obj
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from realtime.config import Settings
from realtime.worker import room_token
from realtime.app import Session, SessionManager
from facetime_runtime.direct import DirectRequest, bind_worker, install, verify_room


def test_binding_keeps_cli_room_ownership_and_exact_caller():
    w = Obj(settings=Obj(camera_vision=True))
    body = DirectRequest(room="cli-room", caller="chert-bridge-test", control="control")
    bind_worker(w, body, "s1")
    assert (w.room_name, w.caller_identity, w.publisher_identity) == (
        "cli-room",
        "chert-bridge-test",
        "chert-avatar-s1",
    )
    assert not w.owns_room and w.publisher_is_agent
    body.video = False
    bind_worker(w, body, "s1")
    assert not w.publish_video and not w.caller_video_enabled
    from livekit import api

    config = Settings(_env_file=None, livekit_api_secret="x" * 32)
    token = room_token(
        config, "cli-room", w.publisher_identity, worker=True, agent=True
    )
    claims = api.TokenVerifier(
        config.livekit_api_key, config.livekit_api_secret.get_secret_value()
    ).verify(token)
    assert claims.video.agent and claims.video.room == "cli-room"


def test_authenticated_idempotent_recovery_and_room_conflict():
    app = FastAPI()
    selected = ContextVar("selection", default={})

    def authorize(request):
        if request.headers.get(
            "x-avatar-config-token"
        ) != "private-test" or request.headers.get("origin"):
            raise HTTPException(401)

    config = Obj(
        authorize_selection=authorize, avatar_id="call07", character_selection=selected
    )
    sessions, created = {}, []

    async def create(avatar, voice, model, on_reserved):
        session = Obj(
            id="s1",
            key="session-secret",
            ended=False,
            worker=Obj(settings=Obj(camera_vision=True)),
        )
        on_reserved(session)
        sessions["s1"] = session
        created.append(session)
        return session

    manager = Obj(create=create, sessions=sessions)
    app.state.voices = Obj(resolve_for_call=AsyncMock(return_value={}))
    verify = AsyncMock()
    close = install(app, manager, config, Obj(), verify=verify)
    body = dict(room="cli-room", caller="chert-bridge-test", control="control")
    headers = {"x-avatar-config-token": "private-test", "x-start-key": "a" * 64}
    with TestClient(app) as client:
        assert client.post("/api/facetime/direct/start", json=body).status_code == 401
        assert (
            client.post(
                "/api/facetime/direct/recover", json=body, headers=headers
            ).status_code
            == 410
        )
        first = client.post("/api/facetime/direct/start", json=body, headers=headers)
        assert first.status_code == 201
        assert (
            client.post(
                "/api/facetime/direct/recover", json=body, headers=headers
            ).json()
            == first.json()
        )
        assert (
            client.post(
                "/api/facetime/direct/start",
                json={**body, "room": "other"},
                headers=headers,
            ).status_code
            == 409
        )
        assert len(created) == 1 and verify.await_count == 1
        assert not created[0].worker.owns_room
        sessions["s1"].ended = True
        assert (
            client.post(
                "/api/facetime/direct/recover", json=body, headers=headers
            ).status_code
            == 410
        )
        client.portal.call(close)


def test_paired_handoff_requires_opt_in_and_keeps_capability_out_of_response(
    monkeypatch,
):
    app = FastAPI()
    sessions = {}
    created = []
    config = Obj(
        authorize_selection=lambda _: None,
        avatar_id="call07",
        character_selection=ContextVar("paired-selection", default={}),
    )

    async def create(avatar, voice, model, on_reserved):
        session = Obj(
            id="p1",
            key="session-key",
            ended=False,
            worker=Obj(settings=Obj(camera_vision=True)),
        )
        on_reserved(session)
        sessions["p1"] = session
        created.append(session)
        return session

    app.state.voices = Obj(resolve_for_call=AsyncMock(return_value={}))
    close = install(
        app, Obj(create=create, sessions=sessions), config, Obj(), verify=AsyncMock()
    )
    body = dict(
        room="cli-room",
        caller="chert-bridge-test",
        control="control",
        paired=dict(port=45678, token="b" * 64),
    )
    headers = {"x-start-key": "c" * 64}
    with TestClient(app) as client:
        monkeypatch.delenv("CHERT_ENABLE_PAIRED_HANDOFF", raising=False)
        assert (
            client.post(
                "/api/facetime/direct/start", json=body, headers=headers
            ).status_code
            == 409
        )
        assert not created
        monkeypatch.setenv("CHERT_ENABLE_PAIRED_HANDOFF", "1")
        result = client.post("/api/facetime/direct/start", json=body, headers=headers)
        assert result.status_code == 201 and result.json()["transport"] == "paired"
        assert "b" * 64 not in result.text
        assert created[0].worker.paired_handoff == body["paired"]
        assert created[0].worker.recording_publisher_identity == body["control"]
        assert not created[0].worker.owns_room
        changed = {**body, "paired": dict(port=45679, token="d" * 64)}
        assert (
            client.post(
                "/api/facetime/direct/recover", json=changed, headers=headers
            ).status_code
            == 409
        )
        client.portal.call(close)


def test_manager_teardown_never_deletes_cli_owned_room(tmp_path):
    # Exercise the actual manager close path, including report serialization.
    manager = SessionManager(Settings(_env_file=None, state_dir=tmp_path), Obj())
    worker = Obj(
        owns_room=False,
        room_name="cli-owned",
        close=AsyncMock(),
        catalog=Obj(image=lambda _: tmp_path / "absent.png"),
    )
    session = Session(
        id="s1",
        key="test-session-key",
        worker=worker,
        final_metrics={},
        model_id="avatarforever",
        mode="voice",
        avatar_id="call07",
        voice_selection=None,
        end_reason="test",
    )
    manager.active = "s1"
    with patch("realtime.app.delete_room", new=AsyncMock()) as delete:
        asyncio.run(manager._close(session))
        delete.assert_not_awaited()
    worker.close.assert_awaited_once()
    assert manager.active is None


def test_verification_waits_for_retiring_queue_but_rejects_other_publishers():
    import pytest

    settings = Obj(
        livekit_url="wss://test.invalid",
        livekit_api_key="key",
        livekit_api_secret=Obj(get_secret_value=lambda: "secret"),
    )
    body = DirectRequest(room="cli-room", caller="chert-bridge-test", control="control")

    def snapshot(control_tracks=(), others=()):
        return Obj(
            participants=[
                Obj(identity=body.caller, tracks=[]),
                Obj(
                    identity=body.control, tracks=[Obj(name=t) for t in control_tracks]
                ),
                *others,
            ]
        )

    async def run():
        client = AsyncMock()
        client.room.list_participants.side_effect = [
            snapshot(["queue-video"]),
            snapshot(),
        ]
        client.__aenter__.return_value = client
        with patch("facetime_runtime.direct.api.LiveKitAPI", return_value=client):
            await verify_room(settings, body)
        assert client.room.list_participants.await_count == 2
        for value in [
            snapshot(["avatar-video"]),
            snapshot([], [Obj(identity="other", tracks=[Obj(name="queue-video")])]),
            snapshot(["queue-video"]),
        ]:
            client = AsyncMock()
            client.__aenter__.return_value = client
            client.room.list_participants.return_value = value
            with (
                patch("facetime_runtime.direct.api.LiveKitAPI", return_value=client),
                pytest.raises(HTTPException) as error,
            ):
                await verify_room(settings, body, settle_seconds=0)
            assert (
                error.value.status_code == 409
                and client.room.list_participants.await_count == 1
            )

    asyncio.run(run())
