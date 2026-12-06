"""Real process-crash tests with sleeping CPU children, never GPU/model work."""

import asyncio
import json
import os
import sys
import secrets
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import pytest

from facetime_runtime import processes
from facetime_runtime.owner import Owner, Store
from facetime_runtime.test_backend import fixture
from facetime_runtime.test_owner import call
from realtime.config import Settings
from realtime.gpu_pool import GPUWorkerPool
from livekit import api


CHILD_OWNER = r"""
import sys,json,os,subprocess,asyncio
from facetime_runtime.owner import Store
from facetime_runtime.processes import capture
child=subprocess.Popen([sys.executable,'-u','-c',
 "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); print('ready',flush=True); time.sleep(60)"],
 stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
assert child.stdout.readline().strip()==b'ready'
try:
 store=Store(sys.argv[1]); call=json.loads(sys.argv[2])
 plan={'version':1,'application':capture(os.getpid()),'renderer':capture(child.pid),'authority':sys.argv[3]}
 store.create(call,'preparing',recovery_plan=plan)
 if sys.argv[4]=='bound':
  store.update(call['operation_id'],phase='offered',binding={'session_id':'crash-fixture',
  'session_ref':'avatar:crash-fixture','room':sys.argv[5] if len(sys.argv)>5 else 'crash-fixture-room'})
  if len(sys.argv)>5:
   from livekit import api
   async def create_room():
    async with api.LiveKitAPI(os.environ['LIVEKIT_URL'].replace('wss://','https://'),os.environ['LIVEKIT_API_KEY'],os.environ['LIVEKIT_API_SECRET']) as client:
     await client.room.create_room(api.CreateRoomRequest(name=sys.argv[5],empty_timeout=60))
   asyncio.run(create_room())
except BaseException:
 child.kill();child.wait();raise
print(json.dumps(plan),flush=True)
sys.stdin.readline()
os._exit(0)
"""


@pytest.mark.skipif(
    not processes.supported(), reason="Linux pidfd process receipt test"
)
@pytest.mark.parametrize("bound", [False, True])
def test_actual_owner_crash_reconciles_original_child_once(
    tmp_path, monkeypatch, bound
):
    async def run():
        backend, _ = fixture()
        backend.manager.sessions = {}
        c = call()
        state = tmp_path / "owner"
        plan = None
        replacement = None
        parent = await asyncio.create_subprocess_exec(
            sys.executable,
            "-u",
            "-c",
            CHILD_OWNER,
            str(state),
            json.dumps(c),
            backend.room_authority(),
            "bound" if bound else "unbound",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            raw = await asyncio.wait_for(parent.stdout.readline(), 5)
            assert raw, (await parent.stderr.read()).decode()
            plan = json.loads(raw)
            assert processes.gone(plan["application"]) is False
            assert not await processes.retire_renderer(plan, grace=0.1)
            assert processes.gone(plan["renderer"]) is False
            with pytest.raises(OSError):
                Store(state)
            # Invalid boot/namespace/parent and permissions never authorize a signal.
            for change in (
                {"boot": "different-boot"},
                {"namespace": -1},
                {"uid": -1},
                {"ppid": 1},
            ):
                assert not await processes.retire_renderer(
                    {**plan, "renderer": {**plan["renderer"], **change}}, grace=0.1
                )
            parent.stdin.write(b"crash\n")
            await parent.stdin.drain()
            await asyncio.wait_for(parent.wait(), 5)
            assert processes.gone(plan["application"]) is True
            # Simulate a recycled PID receipt: do not signal the replacement.
            assert (
                processes.gone(
                    {**plan["renderer"], "start": plan["renderer"]["start"] + 1}
                )
                is True
            )
            assert processes.gone(plan["renderer"]) is False
            calls = []
            room_exists = bound

            async def list_rooms(request):
                assert processes.gone(plan["renderer"]) is True
                assert list(request.names) == ["crash-fixture-room"]
                calls.append("list")
                return NS(rooms=["owned"] if room_exists else [])

            async def delete_room(request):
                nonlocal room_exists
                assert request.room == "crash-fixture-room"
                calls.append("delete")
                room_exists = False

            class Client:
                async def __aenter__(self):
                    return NS(room=NS(list_rooms=list_rooms, delete_room=delete_room))

                async def __aexit__(self, *_):
                    pass

            backend.service = lambda: Client()
            replacement = Owner(Store(state), backend)
            assert replacement.store.get(c["operation_id"])["recovery_plan"] == plan
            r = await replacement.recover(c, {"acceptance": "unknown"})
            assert r["cleanup"] == "unknown" and not r["settled"]
            assert processes.gone(plan["renderer"]) is False and not calls
            # Wrong room authority cannot terminate even a known orphan.
            monkeypatch.setattr(backend, "room_authority", lambda: "wrong-project")
            r = await replacement.recover(c, {"cancel_requested": True})
            assert (
                r["cleanup"] == "unknown" and processes.gone(plan["renderer"]) is False
            )
            monkeypatch.setattr(backend, "room_authority", lambda: plan["authority"])
            r = await replacement.recover(c, {"cancel_requested": True})
            assert r["settled"] and r["cleanup"] == "clean"
            assert processes.gone(plan["renderer"]) is True
            assert calls == (["list", "delete", "list"] if bound else [])
            assert not replacement.store.pending()
            r = await replacement.recover(c, {"authoritative_terminal": True})
            assert r["cleanup"] == "clean" and calls == (
                ["list", "delete", "list"] if bound else []
            )
        finally:
            if parent.returncode is None:
                parent.kill()
                await parent.wait()
            if plan:
                await processes.retire_renderer(plan, grace=0.1)
            if replacement:
                await replacement.close()

    asyncio.run(run())


def test_resident_renderer_change_cannot_trigger_a_cold_allocation(tmp_path):
    async def run():
        factory = Mock(side_effect=AssertionError("Must not allocate a replacement"))
        pool = GPUWorkerPool(Settings(avatar_idle_motion=False), factory=factory)
        expected = NS(closed=False, open_session=AsyncMock())
        for other in (None, NS(closed=False)):
            pool.worker = other
            with pytest.raises(RuntimeError, match="resident renderer changed"):
                await pool.acquire("call", tmp_path / "image", expected_worker=expected)
            assert pool.owner is None
        pool.worker = expected
        assert (
            await pool.acquire("call", tmp_path / "image", expected_worker=expected)
            is expected
        )
        expected.open_session.assert_awaited_once()
        factory.assert_not_called()

    asyncio.run(run())


def test_legacy_restart_without_receipts_is_not_claimed_clean():
    async def run():
        backend, _ = fixture()
        backend.manager.sessions = {}
        assert not await backend.recover(None)
        assert not await backend.recover(
            {"session_id": "missing", "room": "owned-room"}
        )

    asyncio.run(run())


@pytest.mark.skipif(not processes.supported(), reason="Linux process receipt capture")
def test_backend_persists_resident_plan_before_reservation(tmp_path):
    async def run():
        backend, session = fixture()
        child = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "import time; time.sleep(30)"
        )
        owner = None
        try:
            resident = NS(process=child, closed=False)
            backend.manager.gpu_pool.worker = resident
            owner = Owner(Store(tmp_path / "owner"), backend)
            c = call()

            async def create(*args, on_reserved):
                plan = owner.store.get(c["operation_id"])["recovery_plan"]
                assert (
                    plan["renderer"]["pid"] == child.pid
                    and plan["application"]["pid"] == os.getpid()
                )
                on_reserved(session)
                assert session.worker.expected_gpu is resident
                return session

            backend.manager.create = create
            backend.cleanup = AsyncMock(return_value=True)
            response = await owner.prepare(c, remaining_ms=3000)
            assert response["action"] == "accept"
            assert owner.store.get(c["operation_id"])["phase"] == "offered"
        finally:
            if owner:
                await owner.close()
            if child.returncode is None:
                child.terminate()
            await child.wait()

    asyncio.run(run())


@pytest.mark.skipif(
    os.environ.get("RUN_BYOR_CRASH_ROOM_TEST") != "1" or not processes.supported(),
    reason="Explicit isolated Linux/LiveKit crash rehearsal; no GPU/provider",
)
def test_crash_recovery_deletes_only_its_real_room(tmp_path):
    async def run():
        backend, _ = fixture()
        backend.manager.sessions = {}
        backend.settings = Settings(
            livekit_url=os.environ["LIVEKIT_URL"],
            livekit_api_key=os.environ["LIVEKIT_API_KEY"],
            livekit_api_secret=os.environ["LIVEKIT_API_SECRET"],
        )
        c = call()
        suffix = secrets.token_hex(8)
        room = "byor-crash-" + suffix
        other = "byor-crash-control-" + suffix
        state = tmp_path / "owner"
        parent = None
        plan = None
        owner = None
        async with backend.service() as client:
            try:
                await client.room.create_room(
                    api.CreateRoomRequest(name=other, empty_timeout=60)
                )
                parent = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-u",
                    "-c",
                    CHILD_OWNER,
                    str(state),
                    json.dumps(c),
                    backend.room_authority(),
                    "bound",
                    room,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                raw = await asyncio.wait_for(parent.stdout.readline(), 8)
                assert raw, (await parent.stderr.read()).decode()
                plan = json.loads(raw)
                assert {
                    r.name
                    for r in (
                        await client.room.list_rooms(
                            api.ListRoomsRequest(names=[room, other])
                        )
                    ).rooms
                } == {room, other}
                parent.stdin.write(b"crash\n")
                await parent.stdin.drain()
                await asyncio.wait_for(parent.wait(), 5)
                owner = Owner(Store(state), backend)
                assert (await owner.recover(c, {"acceptance": "unknown"}))[
                    "cleanup"
                ] == "unknown"
                assert processes.gone(plan["renderer"]) is False
                assert {
                    r.name
                    for r in (
                        await client.room.list_rooms(
                            api.ListRoomsRequest(names=[room, other])
                        )
                    ).rooms
                } == {room, other}
                result = await asyncio.wait_for(
                    owner.recover(c, {"authoritative_terminal": True}), 8
                )
                assert result["settled"] and result["cleanup"] == "clean"
                assert processes.gone(plan["renderer"]) is True
                assert {
                    r.name
                    for r in (
                        await client.room.list_rooms(
                            api.ListRoomsRequest(names=[room, other])
                        )
                    ).rooms
                } == {other}
                assert not owner.store.pending()
            finally:
                if parent is not None and parent.returncode is None:
                    parent.kill()
                    await parent.wait()
                if plan:
                    await processes.retire_renderer(plan, grace=0.1)
                if owner:
                    await owner.close()
                for name in (room, other):
                    existing = await client.room.list_rooms(
                        api.ListRoomsRequest(names=[name])
                    )
                    if existing.rooms:
                        await client.room.delete_room(api.DeleteRoomRequest(room=name))
                assert not (
                    await client.room.list_rooms(
                        api.ListRoomsRequest(names=[room, other])
                    )
                ).rooms

    asyncio.run(run())
