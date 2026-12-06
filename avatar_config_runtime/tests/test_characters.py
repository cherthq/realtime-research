import asyncio
import base64
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
from fastapi import FastAPI
from PIL import Image
import pytest

from avatar_config_runtime.characters import CharacterRegistry
from avatar_config_runtime.store import RevisionConflict, normalize_image
from avatar_config_runtime.tests.test_runtime import (
    runtime as runtime_fixture,
    encoded,
    TOKEN,
)
from realtime.start_receipts import StartReceipts

runtime = runtime_fixture


def add(
    runtime,
    ident="maya",
    prompt="You are Maya. Calm and curious.",
    voice="marin",
    revision=0,
):
    sha = runtime.store.current()[1].image_sha256
    return runtime.characters.put(ident, prompt, sha, voice, revision)


def test_registry_versions_do_not_change_dashboard_or_existing_calls(runtime):
    baseline = runtime.store.current()
    old = add(runtime)
    updated = add(runtime, prompt="Updated personality", voice="cedar", revision=1)
    assert (
        updated["revision"] == 2 and old["version"].prompt != updated["version"].prompt
    )
    assert runtime.store.get(old["version_id"]).prompt == old["version"].prompt
    assert runtime.store.current() == baseline and not runtime.store.history()
    reopened = CharacterRegistry(runtime.store)
    assert reopened.get("maya")["voice"] == "cedar"
    with pytest.raises(RevisionConflict):
        add(runtime, revision=1)


def test_line_choices_and_character_versions_are_pinned_at_call_creation(runtime):
    async def scenario():
        add(runtime)
        add(runtime, "leo", "You are Leo.", "cedar")
        runtime.characters.use("maya")
        runtime.characters.use("leo", "line-2")
        captured = []

        async def create(*args):
            voice = SimpleNamespace(instructions="Default", effective_voice="marin")
            runtime.configure_voice(voice)
            captured.append(voice)
            return voice

        runtime.manager.create = create
        runtime.install_admission()
        trial = runtime.trial_request.set(True)
        source = runtime.call_source.set("facetime")
        try:
            selection = {"profile": {"provider": "gpt-live-1.1"}}
            first = await runtime.manager.create("call07", selection, "avatarforever")
            assert first.instructions.startswith("You are Maya.")
            assert "read-only Chert backend" in first.instructions
            add(runtime, prompt="Changed Maya.", revision=1)
            assert first.instructions.startswith("You are Maya.")
            token = runtime.character_selection.set({"line": "line-2"})
            second = await runtime.manager.create("call07", selection, "avatarforever")
            runtime.character_selection.reset(token)
            assert (
                second.instructions.startswith("You are Leo.")
                and second.effective_voice == "cedar"
            )
            assert first.configuration_version != second.configuration_version
        finally:
            runtime.trial_request.reset(trial)
            runtime.call_source.reset(source)

    asyncio.run(scenario())


def test_character_routes_require_auth_and_preparation_before_publication(runtime):
    async def scenario():
        api = FastAPI()
        runtime.install_routes(api)
        auth = {"authorization": "Bearer " + TOKEN}
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api), base_url="http://localhost"
        ) as client:
            path = "/api/avatar-config/characters/maya"
            assert (
                await client.get("/api/avatar-config/characters")
            ).status_code == 401
            payload = {
                "prompt": "You are Maya.",
                "image": encoded("blue"),
                "expectedRevision": 0,
                "voice": "cedar",
            }
            assert (
                await client.post(
                    path,
                    headers={**auth, "origin": "https://example.org"},
                    json=payload,
                )
            ).status_code == 403
            assert (
                await client.post(path, headers=auth, json=payload)
            ).status_code == 409
            assert runtime.characters.list() == []
            runtime.image_switch_verified = True
            runtime.prepare_image = AsyncMock(side_effect=RuntimeError("bad image"))
            assert (
                await client.post(path, headers=auth, json=payload)
            ).status_code == 503
            assert runtime.characters.list() == []
            runtime.prepare_image.side_effect = None
            result = await client.post(path, headers=auth, json=payload)
            assert result.status_code == 200 and result.json()["revision"] == 1
            assert (
                await client.post(path, headers=auth, json=payload)
            ).status_code == 409
            detail = (await client.get(path, headers=auth)).json()
            with Image.open(
                BytesIO(base64.b64decode(detail["portrait_preview"].split(",")[1]))
            ) as image:
                assert image.size == (270, 480)
            assert (
                await client.post(
                    path + "/use", headers=auth, json={"line_id": "line-2"}
                )
            ).status_code == 200
            assert runtime.characters.for_line("line-2")["id"] == "maya"
            assert (
                await client.post(
                    path + "/use", headers=auth, json={"line_id": "../private"}
                )
            ).status_code == 422

    asyncio.run(scenario())


def test_recovery_keeps_pinned_version_and_rejects_changed_character_selection(runtime):
    async def scenario():
        receipts = StartReceipts()
        runtime.bind_receipts(receipts)
        create = AsyncMock(return_value="same-call")
        token = runtime.character_selection.set({"character": "maya"})
        assert await receipts.run("c" * 64, {}, create) == "same-call"
        assert await receipts.run("c" * 64, {}) == "same-call"
        runtime.character_selection.reset(token)
        token = runtime.character_selection.set({"character": "leo"})
        from fastapi import HTTPException

        with pytest.raises(HTTPException, match="changed"):
            await receipts.run("c" * 64, {})
        runtime.character_selection.reset(token)
        create.assert_awaited_once()
        await receipts.close()

    asyncio.run(scenario())


def test_image_preparation_uses_real_wire_contract_and_keeps_resident_worker(
    runtime, tmp_path
):
    """Exercise production IPC validation with a CPU renderer, not a permissive mock."""
    import sys
    from realtime.config import Settings
    from realtime.gpu_client import GPUProcess
    from realtime.gpu_pool import GPUWorkerPool

    async def scenario():
        gpu = GPUProcess(
            [sys.executable, "-m", "realtime.tests.fake_gpu"],
            tmp_path / "preparation.log",
            shared_frames=False,
        )
        pool = GPUWorkerPool(
            Settings(avatarforever_enabled=True, avatar_idle_motion=False)
        )
        runtime.manager.gpu_pool = pool
        opened = []
        original_open = gpu.open_session

        async def observe_open(ident, image):
            opened.append(image)
            await original_open(ident, image)

        gpu.open_session = observe_open
        try:
            await gpu.start()
            pool.worker = gpu
            current = runtime.store.current()[1].image_sha256
            candidate = runtime.store.put_image(normalize_image(encoded("blue")))
            await runtime.prepare_image(candidate, current)
            assert opened == [
                runtime.store.image_path(candidate),
                runtime.store.image_path(current),
            ]
            assert pool.worker is gpu and not gpu.closed and pool.owner is None
            assert runtime.store.current()[1].image_sha256 == current
        finally:
            await gpu.close()

    asyncio.run(scenario())


def test_character_image_import_respects_reserved_facetime_slot(runtime, tmp_path):
    """A durable reservation exists before SessionManager.active is populated."""
    from facetime_runtime.api import install
    from facetime_runtime.test_owner import Backend, call

    async def scenario():
        app = FastAPI()
        runtime.install_routes(app)
        runtime.image_switch_verified = True
        runtime.prepare_image = AsyncMock()
        runtime.manager.admission_guard = None
        original = runtime.store.current()
        add(runtime, "existing")
        backend = Backend()
        shutdown = install(
            app,
            runtime.manager,
            runtime,
            None,
            tmp_path / "owner",
            "project",
            backend=backend,
        )
        backend.owner = app.state.facetime_owner
        config_auth = {"authorization": "Bearer " + TOKEN}
        owner_auth = {"x-avatar-config-token": TOKEN}
        reserved_call = call()
        payload = dict(
            prompt="You are Maya.",
            image=encoded("blue"),
            voice="cedar",
            expectedRevision=0,
        )
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://localhost"
            ) as client:
                prepared = await client.post(
                    "/api/facetime/byor/prepare",
                    headers=owner_auth,
                    json=dict(call=reserved_call, remaining_ms=3000),
                )
                assert (
                    prepared.status_code == 200
                    and prepared.json()["action"] == "accept"
                )
                assert runtime.manager.active is None
                blocked = await client.post(
                    "/api/avatar-config/characters/maya",
                    headers=config_auth,
                    json=payload,
                )
                assert blocked.status_code == 409, blocked.text
                runtime.prepare_image.assert_not_awaited()
                assert [c["id"] for c in runtime.characters.list()] == ["existing"]
                assert runtime.store.current() == original

                # Prompt/voice-only edits of the current image need no renderer.
                updated = await client.post(
                    "/api/avatar-config/characters/existing",
                    headers=config_auth,
                    json=dict(
                        prompt="Updated for the next call.",
                        image=encoded(),
                        voice="cedar",
                        expectedRevision=1,
                    ),
                )
                assert updated.status_code == 200
                runtime.prepare_image.assert_not_awaited()

                ended = await client.post(
                    "/api/facetime/byor/lifecycle",
                    headers=owner_auth,
                    json=dict(
                        call=reserved_call,
                        event=dict(event_id="end", transition="ended"),
                        context={},
                    ),
                )
                assert ended.status_code == 200
                assert backend.closes == 1
                published = await client.post(
                    "/api/avatar-config/characters/maya",
                    headers=config_auth,
                    json=payload,
                )
                assert (
                    published.status_code == 200 and published.json()["revision"] == 1
                )
                runtime.prepare_image.assert_awaited_once()
                assert runtime.store.current() == original
        finally:
            await shutdown()
            await runtime.close()
        assert runtime.manager.admission_guard is None

    asyncio.run(scenario())


def test_active_call_allows_personality_update_for_prepared_nondefault_portrait(
    runtime,
):
    async def scenario():
        app = FastAPI()
        runtime.install_routes(app)
        runtime.image_switch_verified = True
        runtime.prepare_image = AsyncMock()
        auth = {"authorization": "Bearer " + TOKEN}
        initial = dict(
            prompt="You are Maya.",
            image=encoded("blue"),
            voice="cedar",
            expectedRevision=0,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://localhost"
        ) as client:
            path = "/api/avatar-config/characters/maya"
            first = await client.post(path, headers=auth, json=initial)
            assert first.status_code == 200
            pinned = runtime.characters.get("maya")
            runtime.prepare_image.assert_awaited_once()
            runtime.prepare_image.reset_mock()
            runtime.manager.active = "existing-call"
            second = await client.post(
                path,
                headers=auth,
                json={
                    **initial,
                    "prompt": "New personality.",
                    "voice": "marin",
                    "expectedRevision": 1,
                },
            )
            assert second.status_code == 200
            assert second.json()["revision"] == 2
            assert second.json()["image_sha256"] == first.json()["image_sha256"]
            assert (
                pinned["voice"] == "cedar"
                and pinned["version"].prompt == initial["prompt"]
            )
            assert runtime.store.get(pinned["version_id"]) == pinned["version"]
            runtime.prepare_image.assert_not_awaited()
            changed_image = await client.post(
                path,
                headers=auth,
                json={**initial, "image": encoded("green"), "expectedRevision": 2},
            )
            assert changed_image.status_code == 409
            assert runtime.characters.get("maya")["revision"] == 2
            runtime.prepare_image.assert_not_awaited()
        await runtime.close()

    asyncio.run(scenario())
