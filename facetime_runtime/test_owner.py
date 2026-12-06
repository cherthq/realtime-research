import asyncio
import sqlite3
import time

import pytest

from facetime_runtime.owner import Store, Owner, Conflict


def call(operation="operation-1", **updates):
    now = int(time.time() * 1000)
    return dict(
        operation_id=operation,
        project_id="project",
        line_id="line",
        call_id="call-" + operation,
        request_id="request-" + operation,
        deadline_at=now + 4000,
        prepare_deadline_at=now + 3500,
        maximum_session_expires_at=now + 600000,
        media=dict(audio=True, video=True),
        **updates,
    )


class Backend:
    def __init__(self):
        self.available_now = True
        self.allocations = 0
        self.closes = 0
        self.recoveries = 0
        self.ready = asyncio.Event()
        self.ready.set()
        self.clean = True
        self.late = False
        self.recovered = False
        self.bound = asyncio.Event()
        self.owner = None

    async def available(self):
        return self.available_now

    async def prepare(self, call, bind, *, recovery_plan=None):
        # Exercise the reservation-time guard, not a lock held through startup.
        async def create():
            self.owner.check_admission()
            bind(dict(session_ref="avatar:session", session_id="session"))
            self.allocations += 1
            self.bound.set()
            try:
                await self.ready.wait()
            except asyncio.CancelledError:
                if not self.late:
                    raise
                await self.ready.wait()

        await create()

    async def describe(self, binding):
        return {
            "action": "accept",
            "ready": True,
            "session_ref": binding["session_ref"],
        }

    async def cleanup(self, binding):
        self.closes += 1
        return self.clean

    async def recover(self, binding, *, recovery_plan=None):
        self.recoveries += 1
        return self.recovered


def setup(tmp_path):
    backend = Backend()
    owner = Owner(Store(tmp_path / "state"), backend)
    backend.owner = owner
    return owner, backend


def test_duplicate_prepare_and_active_reconciliation_do_not_reallocate_or_end_call(
    tmp_path,
):
    async def run():
        owner, b = setup(tmp_path)
        c = call()
        try:
            a, d = await asyncio.gather(
                owner.prepare(c, remaining_ms=3000), owner.prepare(c, remaining_ms=3000)
            )
            assert a == d and a["action"] == "accept" and b.allocations == 1
            for _ in range(3):
                r = await owner.recover(
                    c,
                    dict(
                        acceptance="unknown",
                        authoritative_terminal=False,
                        cancel_requested=False,
                    ),
                )
                assert r == dict(
                    settled=True, cleanup="pending", session_ref="avatar:session"
                )
            assert b.closes == 0
            with pytest.raises(Conflict):
                await owner.prepare({**c, "line_id": "other"}, remaining_ms=3000)
            with pytest.raises(Conflict):
                await owner.recover(c, dict(session_ref="other", cancel_requested=True))
            assert b.closes == 0
        finally:
            await owner.close()

    asyncio.run(run())


def test_busy_decline_is_final_and_cancel_before_prepare_fences_allocation(tmp_path):
    async def run():
        owner, b = setup(tmp_path)
        c = call()
        try:
            b.available_now = False
            assert (await owner.prepare(c, remaining_ms=3000))["action"] == "decline"
            b.available_now = True
            assert (await owner.prepare(c, remaining_ms=3000))["action"] == "decline"
            second = call("second")
            assert await owner.recover(second, dict(cancel_requested=True)) == dict(
                settled=True, cleanup="clean"
            )
            assert (await owner.prepare(second, remaining_ms=3000))[
                "action"
            ] == "decline"
            assert b.allocations == 0
        finally:
            await owner.close()

    asyncio.run(run())


def test_late_duplicate_prepare_does_not_revoke_an_existing_offer(tmp_path):
    async def run():
        owner, b = setup(tmp_path)
        c = call()
        try:
            assert (await owner.prepare(c, remaining_ms=3000))["action"] == "accept"
            assert owner.store.get(c["operation_id"])["phase"] == "offered"
            owner.clock = lambda: c["deadline_at"] + 1
            assert (await owner.prepare(c, remaining_ms=3000))["action"] == "decline"
            assert b.closes == 0 and not owner.store.get(c["operation_id"])["cancelled"]
            r = await owner.recover(c, dict(acceptance="accept"))
            assert r["settled"] and r["cleanup"] == "pending"
            assert (await owner.recover(c, dict(cancel_requested=True)))[
                "cleanup"
            ] == "clean"
        finally:
            await owner.close()

    asyncio.run(run())


def test_timeout_late_prepare_retains_lease_and_cleans_actual_resource(tmp_path):
    async def run():
        owner, b = setup(tmp_path)
        c = call()
        b.ready.clear()
        b.late = True
        try:
            result = await owner.prepare(c, remaining_ms=25)
            assert result == dict(action="decline") and b.allocations == 1
            assert owner.store.get(c["operation_id"])["cancelled"]
            assert await owner.health() == "unavailable"
            # Recover must be able to observe a pending prepare without waiting
            # for the media startup admission lock.
            pending = await asyncio.wait_for(
                owner.recover(c, dict(cancel_requested=True)), 0.1
            )
            assert pending["settled"] is False and pending["cleanup"] == "pending"
            b.ready.set()
            await asyncio.gather(*owner.jobs.values())
            r = await owner.recover(c, dict(cancel_requested=True))
            assert r["settled"] and r["cleanup"] == "clean" and b.closes == 1
            assert (await owner.prepare(c, remaining_ms=3000))["action"] == "decline"
        finally:
            await owner.close()

    asyncio.run(run())


def test_failed_cleanup_blocks_browser_and_retries_without_another_start(tmp_path):
    async def run():
        owner, b = setup(tmp_path)
        c = call()
        b.clean = False
        try:
            await owner.prepare(c, remaining_ms=3000)
            r = await owner.recover(c, dict(authoritative_terminal=True))
            assert r["settled"] and r["cleanup"] == "pending"
            with pytest.raises(Conflict):
                owner.check_admission()
            assert (await owner.prepare(call("second"), remaining_ms=3000))[
                "action"
            ] == "decline"
            b.clean = True
            assert (await owner.recover(c, dict(cancel_requested=True)))[
                "cleanup"
            ] == "clean"
            assert b.allocations == 1
            owner.check_admission()
        finally:
            await owner.close()

    asyncio.run(run())


def test_terminal_event_dedup_and_conflict_are_persistent(tmp_path):
    async def run():
        owner, b = setup(tmp_path)
        c = call()
        try:
            await owner.prepare(c, remaining_ms=3000)
            event = dict(event_id="terminal-1", transition="ended")
            assert await owner.lifecycle(c, event, {}) == dict(acknowledged=True)
            assert await owner.lifecycle(c, event, {}) == dict(acknowledged=True)
            assert b.closes == 1
            with pytest.raises(Conflict):
                await owner.lifecycle(c, {**event, "transition": "started"}, {})
            assert (
                owner.store.db.execute("SELECT count(*) FROM events").fetchone()[0] == 1
            )
        finally:
            await owner.close()

    asyncio.run(run())


def test_restart_keeps_uncertain_resources_and_never_repeats_preparation(tmp_path):
    async def run():
        owner, b = setup(tmp_path)
        c = call()
        await owner.prepare(c, remaining_ms=3000)
        # Model process loss after preparation: no cleanup request was delivered.
        owner.store.close()
        replacement = Owner(Store(tmp_path / "state"), b)
        b.owner = replacement
        try:
            assert (await replacement.prepare(c, remaining_ms=3000))[
                "action"
            ] == "decline"
            r = await replacement.recover(c, dict(acceptance="unknown"))
            assert (
                r["settled"] is False
                and r["cleanup"] == "unknown"
                and b.recoveries == 0
            )
            r = await replacement.recover(c, dict(authoritative_terminal=True))
            assert r["cleanup"] == "unknown" and b.recoveries == 1
            assert await replacement.health() == "unavailable"
            b.recovered = True
            assert (await replacement.recover(c, dict(cancel_requested=True)))[
                "cleanup"
            ] == "clean"
            assert b.allocations == 1
        finally:
            await replacement.close()

    asyncio.run(run())


def test_store_has_exclusive_process_ownership(tmp_path):
    one = Store(tmp_path / "state")
    try:
        with pytest.raises(OSError):
            Store(tmp_path / "state")
    finally:
        one.close()
    Store(tmp_path / "state").close()


def test_old_store_keeps_unknown_ownership_without_inventing_process_proof(tmp_path):
    path = tmp_path / "legacy"
    path.mkdir(mode=0o700)
    dbpath = path / "operations.sqlite3"
    with sqlite3.connect(dbpath) as db:
        db.execute(
            "CREATE TABLE operations (id TEXT PRIMARY KEY,fingerprint TEXT NOT NULL,call TEXT NOT NULL,phase TEXT NOT NULL,boot TEXT NOT NULL,binding TEXT,cancelled INTEGER NOT NULL DEFAULT 0,reason TEXT)"
        )
        db.execute(
            "INSERT INTO operations(id,fingerprint,call,phase,boot) VALUES(?,?,?,?,?)",
            ("old", "fingerprint", "{}", "ready", "old-boot"),
        )
    dbpath.chmod(0o600)
    store = Store(path)
    try:
        row = store.get("old")
        assert (
            row["phase"] == "uncertain"
            and row["boot"] == "old-boot"
            and row["recovery_plan"] is None
        )
        assert store.pending() == ["old"]
    finally:
        store.close()


def test_missing_backend_binding_is_not_claimed_clean(tmp_path):
    async def run():
        owner, b = setup(tmp_path)
        c = call()

        async def broken(call, bind, *, recovery_plan=None):
            return None

        b.prepare = broken
        try:
            assert (await owner.prepare(c, remaining_ms=3000))["action"] == "decline"
            r = await owner.recover(c, dict(cancel_requested=True))
            assert not r["settled"] and r["cleanup"] == "unknown"
        finally:
            await owner.close()

    asyncio.run(run())
