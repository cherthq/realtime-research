import asyncio
import json

import httpx
import pytest
from fastapi import HTTPException

from realtime.slot_router import SlotRouter
from realtime.multi_gpu_gateway import create_gateway
from avatar_config_runtime.call_logs import CallLogs

BODY = dict(model_id="avatarforever", mode="voice_diagnostic", avatar_id="call07")


def key(n):
    return f"{n:064x}"


class Workers:
    def __init__(self):
        self.busy = [False, False]
        self.ready = [True, True]
        self.receipts = {}
        self.starts = []
        self.lost = False
        self.gate = None

    async def __call__(self, request):
        slot = request.url.port - 18847
        path = request.url.path
        if path == "/api/health":
            return httpx.Response(
                200,
                json=dict(
                    status="ok",
                    avatarforever_ready=self.ready[slot],
                    active_session=self.busy[slot],
                    avatarforever=dict(state="leased" if self.busy[slot] else "loaded"),
                ),
            )
        if path in ("/api/sessions", "/api/sessions/recover"):
            k = request.headers["x-start-key"]
            if path.endswith("/recover"):
                return httpx.Response(
                    201 if (slot, k) in self.receipts else 410,
                    json=self.receipts.get((slot, k), {"detail": "expired"}),
                )
            assert not self.busy[slot], "Worker oversubscribed"
            self.starts.append((slot, k))
            if self.gate:
                await self.gate.wait()
            self.busy[slot] = True
            value = dict(
                id=f"{len(self.starts):024x}",
                session_key="private-session-key",
                connection=dict(url="wss://example.test", token="private-room-token"),
            )
            self.receipts[slot, k] = value
            if self.lost:
                self.lost = False
                raise httpx.ReadError("Response lost")
            return httpx.Response(201, json=value)
        if path.startswith("/api/sessions/"):
            return httpx.Response(
                200
                if request.headers.get("x-session-key") == "private-session-key"
                else 403,
                json=dict(slot=slot),
            )
        return httpx.Response(200, text="asset")


def make(tmp_path, workers, **kw):
    return SlotRouter(
        ["http://127.0.0.1:18847", "http://127.0.0.1:18848"],
        tmp_path / "router.sqlite",
        transport=httpx.MockTransport(workers),
        **kw,
    )


def test_hangup_during_allocation_closes_only_its_late_session(tmp_path):
    async def run():
        w = Workers()
        w.gate = asyncio.Event()
        deletes = []

        async def transport(request):
            if request.method == "DELETE":
                assert request.headers["x-session-key"] == "private-session-key"
                deletes.append(request.url.path)
                w.busy[request.url.port - 18847] = False
            return await w(request)

        r = make(tmp_path, transport)
        try:
            task = asyncio.create_task(r.start(key(1), BODY, {}))
            while not w.starts:
                await asyncio.sleep(0)
            result = await r.cancel_start(key(1))
            assert result["cleanup_pending"]
            assert not deletes
            w.gate.set()
            assert (await task)[0] == 410
            assert deletes == ["/api/sessions/" + "1".zfill(24)]
            with pytest.raises(HTTPException) as error:
                await r.start(key(1), BODY, {})
            assert error.value.status_code == 410
            assert len(w.starts) == 1
            assert (await r.start(key(2), BODY, {}))[0] == 201
        finally:
            await r.close()

    asyncio.run(run())


def test_cancel_before_delayed_start_is_durable_and_does_not_allocate(tmp_path):
    async def run():
        w = Workers()
        r = make(tmp_path, w)
        await r.cancel_start(key(1))
        await r.close()
        r = make(tmp_path, w)
        try:
            with pytest.raises(HTTPException) as error:
                await r.start(key(1), BODY, {})
            assert error.value.status_code == 410
            assert w.starts == []
        finally:
            await r.close()

    asyncio.run(run())


def test_failed_late_cleanup_retains_ownership_until_reconciled(tmp_path):
    async def run():
        w = Workers()
        failed = [True]
        deletions = []

        async def transport(request):
            if request.method == "DELETE":
                deletions.append(request.url.path)
                if failed[0]:
                    return httpx.Response(503, json={"detail": "still closing"})
                w.busy[request.url.port - 18847] = False
            return await w(request)

        r = make(tmp_path, transport)
        try:
            await r.start(key(1), BODY, {})
            await r.cancel_start(key(1))
            await asyncio.gather(*list(r.jobs.values()), return_exceptions=True)
            assert (
                r._row(__import__("hashlib").sha256(key(1).encode()).hexdigest())[4]
                == "uncertain"
            )
            assert (await r.snapshot())["available_slots"] == 1
            failed[0] = False
            await r.reconcile()
            assert len(deletions) == 2
            assert (await r.snapshot())["available_slots"] == 2
            assert len(w.starts) == 1
        finally:
            await r.close()

    asyncio.run(run())


def test_two_calls_fifo_cleanup_and_sticky_routes(tmp_path):
    async def run():
        w = Workers()
        r = make(tmp_path, w)
        try:
            a, b = await asyncio.gather(
                r.start(key(1), BODY, {}), r.start(key(2), BODY, {})
            )
            assert [x[0] for x in w.starts] == [0, 1]
            assert r.slot_for(a[1]["id"]) == 0 and r.slot_for(b[1]["id"]) == 1
            assert (await r.start(key(3), BODY, {}))[0] == 202
            assert (await r.start(key(4), BODY, {}))[1]["position"] == 2
            # A broken/tearing-down worker must not be offered even with no active session.
            w.busy[0] = False
            w.ready[0] = False
            r.checked = float("-inf")
            assert (await r.visit(key(3)))["state"] == "waiting"
            w.ready[0] = True
            r.checked = float("-inf")
            assert (await r.visit(key(3)))["state"] == "ready"
            assert (await r.visit(key(4)))["state"] == "waiting"
            assert (await r.start(key(3), BODY, {}))[0] == 201
            assert len(w.starts) == 3
        finally:
            await r.close()

    asyncio.run(run())


def test_inflight_allocations_fence_idle_health_and_survive_client_cancellation(
    tmp_path,
):
    async def run():
        w = Workers()
        w.gate = asyncio.Event()
        r = make(tmp_path, w)
        tasks = [asyncio.create_task(r.start(key(n), BODY, {})) for n in (1, 2)]
        try:
            while len(w.starts) < 2:
                await asyncio.sleep(0)
            assert (await r.start(key(3), BODY, {}))[0] == 202
            tasks[0].cancel()
            await asyncio.gather(tasks[0], return_exceptions=True)
            w.gate.set()
            await tasks[1]
            assert (await r.start(key(1), BODY, {}, recover=True))[0] == 201
            assert len(w.starts) == 2
        finally:
            w.gate.set()
            await r.close()

    asyncio.run(run())


def test_lost_response_restart_and_changed_payload(tmp_path):
    async def run():
        w = Workers()
        w.lost = True
        r = make(tmp_path, w)
        result = await r.start(key(1), BODY, {"x-character-id": "maya"})
        assert result[0] == 201 and len(w.starts) == 1
        await r.close()
        r = make(tmp_path, w)
        try:
            assert r.slot_for(result[1]["id"]) == 0
            recovered = await r.start(
                key(1), BODY, {"x-character-id": "maya"}, recover=True
            )
            assert recovered == result and len(w.starts) == 1
            with pytest.raises(HTTPException) as error:
                await r.start(key(1), BODY, {"x-character-id": "other"})
            assert error.value.status_code == 409
            with pytest.raises(HTTPException):
                await r.start(key(999), BODY, {}, recover=True)
            assert len(w.starts) == 1
        finally:
            await r.close()

    asyncio.run(run())


def test_dead_offers_and_heartbeats_release_fifo(tmp_path):
    async def run():
        t = [0.0]
        w = Workers()
        r = make(tmp_path, w, clock=lambda: t[0])
        try:
            assert (await r.visit(key(1), join=True))["state"] == "ready"
            assert (await r.visit(key(2), join=True))["state"] == "ready"
            assert (await r.visit(key(3), join=True))["state"] == "waiting"
            t[0] = 31
            assert (await r.visit(key(3)))["state"] == "ready"
            with pytest.raises(HTTPException):
                await r.visit(key(1))
            await r.leave(key(3))
            w.busy = [True, True]
            t[0] = 40
            await r.visit(key(4), join=True)
            t[0] = 131
            with pytest.raises(HTTPException):
                await r.visit(key(4))
        finally:
            await r.close()

    asyncio.run(run())


def test_gateway_keeps_session_auth_and_never_exposes_worker_secrets(tmp_path):
    async def run():
        w = Workers()

        async def streamed(request):
            result = await w(request)
            return httpx.Response(
                result.status_code,
                headers=result.headers,
                stream=httpx.ByteStream(result.content),
            )

        app = create_gateway(
            ["http://127.0.0.1:18847", "http://127.0.0.1:18848"],
            tmp_path / "gateway.sqlite",
            transport=httpx.MockTransport(streamed),
        )
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://127.0.0.1:18837"
            ) as c:
                a = await c.post(
                    "/api/sessions", json=BODY, headers={"x-queue-key": key(1)}
                )
                b = await c.post(
                    "/api/sessions", json=BODY, headers={"x-start-key": key(2)}
                )
                sid = b.json()["id"]
                assert a.status_code == b.status_code == 201
                assert (await c.get("/api/sessions/" + sid)).status_code == 403
                assert (
                    await c.get(
                        "/api/sessions/" + sid,
                        headers={"x-session-key": "private-session-key"},
                    )
                ).json()["slot"] == 1
                assert (await c.get("/api/sessions/" + "f" * 24)).status_code == 404
                denied = await c.post(
                    "/api/sessions",
                    json=BODY,
                    headers={"origin": "https://evil.test", "x-start-key": key(3)},
                )
                assert denied.status_code == 403
                assert (
                    await c.get("/api/health", headers={"host": "evil.test"})
                ).status_code == 400
                health = (await c.get("/api/health")).json()
                assert (
                    health["capacity"] == 2 and health["session_limit_seconds"] == 300
                )
                assert "private-" not in json.dumps(health)
                assert (
                    await c.post(
                        "/api/sessions", json=BODY, headers={"x-start-key": key(3)}
                    )
                ).status_code == 202

    asyncio.run(run())


def test_call_log_restart_does_not_interrupt_another_worker(tmp_path):
    a = CallLogs(tmp_path, "secret", owner="gpu0")
    b = CallLogs(tmp_path, "secret", owner="gpu1")
    a.begin("a" * 24, "facetime", "v1")
    b.begin("b" * 24, "browser", "v1")
    a = CallLogs(tmp_path, "secret", owner="gpu0")
    assert a.get("a" * 24)["status"] == "interrupted"
    assert b.get("b" * 24)["status"] == "recording"


def test_call_limit_starts_on_connection_and_never_resets(monkeypatch):
    from types import SimpleNamespace
    import realtime.app as serving
    from realtime.config import Settings

    clock = [1000.0]
    events = []
    worker = SimpleNamespace(
        status="listening", connected_user=False, last_presence=1000.0, error=None
    )
    session = serving.Session("a" * 24, "key", "call07", worker, created=0)
    manager = object.__new__(serving.SessionManager)
    manager.config = Settings(
        _env_file=None, reconnect_grace_seconds=10000, session_limit_seconds=300
    )
    manager.active = session.id
    manager.sessions = {session.id: session}

    async def tick(_):
        if session.call_started is None and clock[0] == 1000:
            clock[0] = 1100
        elif session.call_started is None:
            worker.connected_user = True
            clock[0] = 1200
        elif clock[0] == 1200:
            worker.connected_user = False
            clock[0] = 1300
        elif clock[0] == 1300:
            worker.connected_user = True
            clock[0] = 1499
        else:
            clock[0] = 1501

    async def close(s, reason):
        events.append((s.call_started, clock[0], reason))
        # Explicit reaper shutdown, distinct from a cancelled child cleanup.
        asyncio.current_task().cancel()
        raise asyncio.CancelledError

    manager.close = close
    monkeypatch.setattr(serving.asyncio, "sleep", tick)
    monkeypatch.setattr(serving.time, "monotonic", lambda: clock[0])

    async def run():
        task = asyncio.create_task(manager.reap())
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert events == [(1200, 1501, "session_limit")]
