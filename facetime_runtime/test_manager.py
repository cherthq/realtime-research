import asyncio
import importlib
from unittest.mock import AsyncMock

import pytest

from facetime_runtime.owner import Owner, Store
from facetime_runtime.test_owner import Backend as FakeBackend, call
from realtime.catalog import Catalog
from realtime.config import Settings


class FakeWorker:
    """Only the session manager boundary, independent of other test modules."""

    def __init__(self, *args, **kwargs):
        self.catalog = args[3]
        self.room_name = "reservation-test"
        self.closed = False
        self.status = "preparing"
        self.state_changed = asyncio.Event()

    async def start(self):
        self.status = "listening"

    async def close(self):
        self.closed = True
        self.status = "ended"

    def snapshot(self):
        return {"state": self.status}


def test_real_manager_persists_reservation_before_start_and_cleans_failed_hook(
    monkeypatch, tmp_path
):
    module = importlib.import_module("realtime.app")
    order = []

    class Worker(FakeWorker):
        async def start(self):
            order.append("start")
            assert order == ["bound", "start"]
            await super().start()

    monkeypatch.setattr(module, "DemoWorker", Worker)
    monkeypatch.setattr(module, "delete_room", AsyncMock())
    monkeypatch.setattr(module, "ROOT", tmp_path)

    async def run():
        settings = Settings(avatar_catalog="research")
        manager = module.SessionManager(settings, Catalog(settings))
        session = await manager.create(
            "ref01", on_reserved=lambda s: order.append("bound")
        )
        assert manager.active == session.id
        await manager.close(session)
        assert manager.active is None
        order.clear()

        def failing_hook(s):
            raise RuntimeError("journal unavailable")

        with pytest.raises(RuntimeError, match="journal unavailable"):
            await manager.create("ref01", on_reserved=failing_hook)
        assert not order and manager.active is None
        assert all(s.ended and s.worker.closed for s in manager.sessions.values())

    asyncio.run(run())


def test_guard_runs_after_waiting_for_real_manager_lock(monkeypatch, tmp_path):
    module = importlib.import_module("realtime.app")
    monkeypatch.setattr(module, "DemoWorker", FakeWorker)

    async def run():
        settings = Settings(avatar_catalog="research")
        manager = module.SessionManager(settings, Catalog(settings))
        owner = Owner(Store(tmp_path / "state"), FakeBackend())
        manager.admission_guard = owner.check_admission
        await manager.lock.acquire()
        waiter = asyncio.create_task(manager.create("ref01"))
        await asyncio.sleep(0)
        owner.store.create(call(), "uncertain")
        manager.lock.release()
        with pytest.raises(ValueError, match="owns admission"):
            await waiter
        assert manager.active is None and not manager.sessions
        owner.store.close()

    asyncio.run(run())
