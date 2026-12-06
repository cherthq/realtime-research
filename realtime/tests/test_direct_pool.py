import asyncio
import json

import httpx
import pytest
from fastapi import HTTPException

from realtime.multi_gpu_gateway import create_gateway
from realtime.tests.test_slot_router import Workers, make, key, BODY

TOKEN = "test-configuration-" + "x" * 32
DIRECT = dict(
    room="cli-one", caller="chert-bridge-test", control="cli-control", video=True
)


class DirectWorkers(Workers):
    def __init__(self):
        super().__init__()
        self.paths = []

    async def __call__(self, request):
        assert "_router_direct" not in request.headers
        self.paths.append(request.url.path)
        direct = request.url.path.startswith("/api/facetime/direct/")
        if direct:
            path = (
                "/api/sessions/recover"
                if request.url.path.endswith("/recover")
                else "/api/sessions"
            )
            request = httpx.Request(
                request.method,
                request.url.copy_with(path=path),
                headers=request.headers,
                content=request.content,
            )
        response = await super().__call__(request)
        if direct and response.status_code == 201:
            value = response.json()
            value.pop("connection", None)
            value["transport"] = "direct"
            return httpx.Response(201, json=value)
        return response


def test_direct_and_browser_calls_share_capacity_and_fifo(tmp_path):
    async def run():
        w = DirectWorkers()
        r = make(tmp_path, w)
        try:
            a, b = await asyncio.gather(
                r.start(key(1), DIRECT, {}, direct=True), r.start(key(2), BODY, {})
            )
            assert a[1]["transport"] == "direct" and r.slot_for(a[1]["id"]) == 0
            assert r.slot_for(b[1]["id"]) == 1
            assert (
                await r.start(key(3), {**DIRECT, "room": "cli-three"}, {}, direct=True)
            )[0] == 202
            assert (await r.start(key(4), BODY, {}))[1]["position"] == 2
            w.busy[1] = False
            r.checked = float("-inf")
            assert (await r.visit(key(3)))["state"] == "ready"
            assert (await r.visit(key(4)))["state"] == "waiting"
            c = await r.start(key(3), {**DIRECT, "room": "cli-three"}, {}, direct=True)
            assert c[0] == 201 and r.slot_for(c[1]["id"]) == 1
            assert len(w.starts) == 3
        finally:
            await r.close()

    asyncio.run(run())


def test_direct_receipts_keep_route_on_lost_response_and_router_restart(tmp_path):
    async def run():
        w = DirectWorkers()
        w.lost = True
        r = make(tmp_path, w)
        a = await r.start(key(1), DIRECT, {}, direct=True)
        assert "/api/facetime/direct/recover" in w.paths
        await r.close()
        r = make(tmp_path, w)
        try:
            assert await r.start(key(1), DIRECT, {}, direct=True, recover=True) == a
            for payload, direct in [
                (DIRECT, False),
                ({**DIRECT, "room": "different"}, True),
            ]:
                with pytest.raises(HTTPException) as error:
                    await r.start(key(1), payload, {}, direct=direct)
                assert error.value.status_code == 409
            assert len(w.starts) == 1
        finally:
            await r.close()

    asyncio.run(run())


def test_same_cli_room_cannot_reserve_both_gpus_and_can_reuse_after_cleanup(tmp_path):
    async def run():
        w = DirectWorkers()
        r = make(tmp_path, w)
        try:
            await r.start(key(1), DIRECT, {}, direct=True)
            with pytest.raises(HTTPException) as error:
                await r.start(key(2), DIRECT, {}, direct=True)
            assert error.value.status_code == 409 and len(w.starts) == 1
            assert (await r.snapshot())["available_slots"] == 1
            w.busy[0] = False
            r.checked = float("-inf")
            assert (await r.start(key(3), DIRECT, {}, direct=True))[0] == 201
            assert len(w.starts) == 2
        finally:
            await r.close()

    asyncio.run(run())


def test_gateway_direct_is_opt_in_authenticated_and_cannot_bypass_queue(tmp_path):
    async def run(enabled):
        w = DirectWorkers()
        app = create_gateway(
            ["http://127.0.0.1:18847", "http://127.0.0.1:18848"],
            tmp_path / f"gateway-{enabled}.sqlite",
            transport=httpx.MockTransport(w),
            direct_token=TOKEN if enabled else "",
        )
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://127.0.0.1:18837"
            ) as c:
                headers = {"x-start-key": key(1), "x-avatar-config-token": TOKEN}
                assert (
                    await c.post("/api/facetime/direct/start", json=DIRECT)
                ).status_code == (401 if enabled else 409)
                assert not app.state.router.places and not w.starts
                if not enabled:
                    return
                assert (
                    await c.post(
                        "/api/facetime/direct/start",
                        json=DIRECT,
                        headers={**headers, "origin": "http://127.0.0.1:18837"},
                    )
                ).status_code == 403
                assert (
                    await c.post(
                        "/api/facetime/direct/start",
                        json={**DIRECT, "url": "https://evil.test"},
                        headers=headers,
                    )
                ).status_code == 422
                assert (
                    await c.post(
                        "/api/facetime/direct/recover", json=DIRECT, headers=headers
                    )
                ).status_code == 410
                assert (
                    await c.post(
                        "/api/facetime/direct/start", json=DIRECT, headers=headers
                    )
                ).status_code == 201
                assert (
                    await c.post(
                        "/api/sessions", json=BODY, headers={"x-start-key": key(2)}
                    )
                ).status_code == 201
                queued = await c.post(
                    "/api/facetime/direct/start",
                    json={**DIRECT, "room": "cli-three"},
                    headers={**headers, "x-start-key": key(3)},
                )
                assert queued.status_code == 202 and queued.json()["position"] == 1
                assert len(w.starts) == 2
                assert TOKEN not in json.dumps((await c.get("/api/health")).json())

    asyncio.run(run(False))
    asyncio.run(run(True))
