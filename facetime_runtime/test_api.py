import asyncio
import hmac
from types import SimpleNamespace

from fastapi import FastAPI, HTTPException
import httpx

from facetime_runtime.api import install
from facetime_runtime.test_owner import Backend, call


def test_private_api_enforces_project_auth_and_preserves_active_reconciliation(
    tmp_path,
):
    async def run():
        app = FastAPI()
        manager = SimpleNamespace(admission_guard=None)
        secret = "test-only-private-token-" + "x" * 32

        def authorize(request):
            if not hmac.compare_digest(
                request.headers.get("x-avatar-config-token", ""), secret
            ):
                raise HTTPException(401)
            if request.headers.get("origin"):
                raise HTTPException(403)

        backend = Backend()
        shutdown = install(
            app,
            manager,
            SimpleNamespace(authorize_selection=authorize),
            None,
            tmp_path / "state",
            "project",
            backend=backend,
        )
        backend.owner = app.state.facetime_owner
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://test"
            ) as client:
                c = call()
                body = dict(call=c, remaining_ms=3000)
                auth = {"x-avatar-config-token": secret}
                assert (
                    await client.get("/api/facetime/byor/health")
                ).status_code == 401
                assert (
                    await client.post(
                        "/api/facetime/byor/prepare",
                        headers={**auth, "origin": "https://foreign.invalid"},
                        json=body,
                    )
                ).status_code == 403
                assert (
                    await client.post(
                        "/api/facetime/byor/prepare",
                        headers=auth,
                        json={**body, "call": {**c, "project_id": "other"}},
                    )
                ).status_code == 403
                assert backend.allocations == 0
                result = await client.post(
                    "/api/facetime/byor/prepare", headers=auth, json=body
                )
                assert result.status_code == 200 and result.json()["action"] == "accept"
                assert (
                    await client.get("/api/facetime/byor/health", headers=auth)
                ).json()["status"] == "unavailable"
                with __import__("pytest").raises(HTTPException) as e:
                    manager.admission_guard()
                assert e.value.status_code == 409
                result = await client.post(
                    "/api/facetime/byor/recover",
                    headers=auth,
                    json={"call": c, "context": {"acceptance": "unknown"}},
                )
                assert result.json()["cleanup"] == "pending" and backend.closes == 0
                result = await client.post(
                    "/api/facetime/byor/lifecycle",
                    headers=auth,
                    json={
                        "call": c,
                        "event": {"event_id": "end", "transition": "ended"},
                        "context": {},
                    },
                )
                assert result.json() == {"acknowledged": True}
                assert backend.closes == 1 and backend.allocations == 1
                manager.admission_guard()
                assert (
                    await client.post(
                        "/api/facetime/byor/prepare", headers=auth, content="x" * 16385
                    )
                ).status_code == 413
        finally:
            await shutdown()
        assert manager.admission_guard is None

    asyncio.run(run())


def test_known_accepted_call_with_missing_journal_is_never_reported_clean(tmp_path):
    async def run():
        from facetime_runtime.test_owner import setup

        owner, b = setup(tmp_path)
        c = call()
        try:
            result = await owner.recover(
                c,
                dict(
                    acceptance="accept",
                    session_ref="avatar:missing",
                    authoritative_terminal=True,
                ),
            )
            assert result == dict(
                settled=False, cleanup="unknown", session_ref="avatar:missing"
            )
            assert (await owner.prepare(c, remaining_ms=3000))["action"] == "decline"
            assert b.allocations == 0 and await owner.health() == "unavailable"
        finally:
            await owner.close()

    asyncio.run(run())
