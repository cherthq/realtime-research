"""FIFO admission and durable sticky routing for isolated single-GPU backends.

Run one router process. An upstream owns its lease until teardown completes;
an ambiguous start keeps its slot fenced until recovery resolves it.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import time

from fastapi import HTTPException
import httpx


def ticket_key(value):
    if not re.fullmatch(r"[a-f0-9]{64}", value):
        raise HTTPException(428, "Join the waiting queue before starting a call.")
    return hashlib.sha256(value.encode()).hexdigest()


@dataclass
class Place:
    seen: float
    slot: int | None = None
    deadline: float | None = None


class SlotRouter:
    def __init__(
        self,
        origins,
        database: Path,
        *,
        token="",
        transport=None,
        clock=time.monotonic,
        heartbeat=90,
        claim_seconds=30,
        capacity=100,
    ):
        if not origins or len(set(origins)) != len(origins):
            raise ValueError("Distinct worker origins are required")
        self.clock, self.heartbeat, self.claim_seconds, self.capacity = (
            clock,
            heartbeat,
            claim_seconds,
            capacity,
        )
        self.clients = [
            httpx.AsyncClient(
                base_url=o,
                transport=transport,
                headers={"Authorization": f"Bearer {token}"} if token else {},
                timeout=httpx.Timeout(40, connect=3),
                follow_redirects=False,
            )
            for o in origins
        ]
        database.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db = sqlite3.connect(database)
        database.chmod(0o600)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS deployment (name TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        encoded_origins = json.dumps(list(origins))
        saved_origins = self.db.execute(
            "SELECT value FROM deployment WHERE name='origins'"
        ).fetchone()
        if saved_origins and saved_origins[0] != encoded_origins:
            raise ValueError("Worker order changed for an existing routing database")
        self.db.execute(
            "INSERT OR IGNORE INTO deployment VALUES ('origins',?)", (encoded_origins,)
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS starts (key TEXT PRIMARY KEY, slot INTEGER NOT NULL, fingerprint TEXT NOT NULL, payload TEXT NOT NULL, headers TEXT NOT NULL, state TEXT NOT NULL, sid TEXT)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS routes (sid TEXT PRIMARY KEY, slot INTEGER NOT NULL)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS direct_bindings (room_hash TEXT PRIMARY KEY, key TEXT NOT NULL UNIQUE)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS cancelled_starts (key TEXT PRIMARY KEY, created REAL NOT NULL)"
        )
        self.db.commit()
        self.places = {}
        self.jobs = {}
        self.lock = asyncio.Lock()
        self.health = [{} for _ in origins]
        self.checked = float("-inf")
        self.closed = False

    def _row(self, key):
        return self.db.execute(
            "SELECT slot,fingerprint,payload,headers,state,sid FROM starts WHERE key=?",
            (key,),
        ).fetchone()

    async def _health(self, slot):
        try:
            r = await self.clients[slot].get("/api/health", timeout=3)
            r.raise_for_status()
            return r.json()
        except (httpx.HTTPError, ValueError):
            return {}

    @staticmethod
    def free(health):
        return (
            health.get("avatarforever_ready") is True
            and health.get("active_session") is False
            and health.get("avatarforever", {}).get("state", "loaded") == "loaded"
        )

    async def refresh(self, *, force=False):
        """Caller holds lock, including while observations are in flight."""
        if force or self.clock() - self.checked >= 1:
            self.health = await asyncio.gather(
                *(self._health(i) for i in range(len(self.clients)))
            )
            self.checked = self.clock()
            for slot, health in enumerate(self.health):
                if self.free(health):
                    # An acknowledged active call can be released only after the
                    # authoritative backend says its GPU lease has been released.
                    self.db.execute(
                        "UPDATE starts SET state='ended' WHERE slot=? AND state='active'",
                        (slot,),
                    )
            self.db.execute(
                "DELETE FROM direct_bindings WHERE key IN (SELECT key FROM starts WHERE state='ended')"
            )
            self.db.commit()
        now = self.clock()
        for key, place in list(self.places.items()):
            if now - place.seen >= self.heartbeat or (
                place.deadline is not None and now >= place.deadline
            ):
                self.places.pop(key)
        fenced = {
            r[0]
            for r in self.db.execute(
                "SELECT slot FROM starts WHERE state IN ('starting','active','uncertain')"
            )
        }
        available = {i for i, h in enumerate(self.health) if self.free(h)} - fenced
        for place in self.places.values():
            if place.slot not in available:
                place.slot = place.deadline = None
            elif place.slot is not None:
                available.remove(place.slot)
        for place in self.places.values():
            if place.slot is None and available:
                place.slot = min(available)
                available.remove(place.slot)
                place.deadline = now + self.claim_seconds

    def status(self, key):
        place = self.places.get(key)
        if place is None:
            row = self._row(key)
            if row and row[4] in ("starting", "uncertain"):
                return dict(
                    state="starting",
                    position=0,
                    waiting=len(self.places),
                    turn_expires_in=None,
                    backend_ready=True,
                    poll_after_seconds=2,
                    capacity=len(self.clients),
                    session_limit_seconds=300,
                )
            raise HTTPException(410, "Your queue place expired. Join again.")
        waiting_before = sum(
            p.slot is None
            for k, p in self.places.items()
            if list(self.places).index(k) < list(self.places).index(key)
        )
        return dict(
            state="ready" if place.slot is not None else "waiting",
            position=0 if place.slot is not None else waiting_before + 1,
            waiting=sum(p.slot is None for p in self.places.values()),
            turn_expires_in=max(0, math.ceil(place.deadline - self.clock()))
            if place.deadline is not None
            else None,
            backend_ready=any(h.get("avatarforever_ready") for h in self.health),
            poll_after_seconds=2,
            capacity=len(self.clients),
            session_limit_seconds=300,
        )

    async def visit(self, raw_key, *, join=False):
        key = ticket_key(raw_key)
        async with self.lock:
            await self.refresh()
            if key not in self.places and join and self._row(key) is None:
                if len(self.places) >= self.capacity:
                    raise HTTPException(
                        429, "The queue is full. Please try again later."
                    )
                self.places[key] = Place(self.clock())
                await self.refresh()
            result = self.status(key)
            if key in self.places:
                self.places[key].seen = self.clock()
            return result

    async def leave(self, raw_key):
        key = ticket_key(raw_key)
        async with self.lock:
            row = self._row(key)
            if row and row[4] in ("starting", "active", "uncertain"):
                raise HTTPException(409, "Your call is already connecting or active.")
            self.places.pop(key, None)
            await self.refresh()
        return {"left": True}

    async def start(self, raw_key, payload, headers, *, recover=False, direct=False):
        key = ticket_key(raw_key)
        # Pin all call-affecting selectors, not just the body, to one receipt.
        headers = {
            k: v
            for k, v in headers.items()
            if k
            in (
                "x-call-source",
                "x-character-id",
                "x-chert-line-id",
                "x-avatar-config-token",
            )
        }
        headers["x-start-key"] = raw_key
        if direct:
            # Private durable routing metadata, never accepted from HTTP headers
            # and removed before sending upstream. Relay receipt hashes stay valid.
            headers["_router_direct"] = "1"
        canonical = json.dumps(
            [payload, headers], sort_keys=True, separators=(",", ":")
        )
        fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
        async with self.lock:
            if self._cancelled(key):
                raise HTTPException(410, "This call start was cancelled.")
            row = self._row(key)
            if row:
                if row[1] != fingerprint:
                    raise HTTPException(409, "The call-start request has changed.")
                if row[4] == "ended":
                    raise HTTPException(
                        410, "This call has ended. Join again for a new call."
                    )
                task = self.jobs.get(key)
                if task is None:
                    task = self.launch(key, row[0], payload, headers, recover=True)
            else:
                if recover:
                    if key in self.places:
                        return 202, {"queued": True, **self.status(key)}
                    raise HTTPException(410, "No call-start receipt exists.")
                await self.refresh(force=True)
                # Direct SDK starts can join atomically, but never jump the FIFO.
                if key not in self.places:
                    if len(self.places) >= self.capacity:
                        raise HTTPException(429, "The waiting queue is full.")
                    self.places[key] = Place(self.clock())
                    await self.refresh()
                place = self.places[key]
                place.seen = self.clock()
                if place.slot is None:
                    return 202, {"queued": True, **self.status(key)}
                slot = place.slot
                if direct:
                    room_hash = hashlib.sha256(payload["room"].encode()).hexdigest()
                    binding = self.db.execute(
                        "SELECT key FROM direct_bindings WHERE room_hash=?",
                        (room_hash,),
                    ).fetchone()
                    if binding and binding[0] != key:
                        self.places.pop(key, None)
                        raise HTTPException(
                            409, "That CLI room already has a reserved publisher."
                        )
                    self.db.execute(
                        "INSERT OR REPLACE INTO direct_bindings VALUES (?,?)",
                        (room_hash, key),
                    )
                self.db.execute(
                    "INSERT INTO starts VALUES (?,?,?,?,?,'starting',NULL)",
                    (key, slot, fingerprint, json.dumps(payload), json.dumps(headers)),
                )
                self.db.commit()  # Persist before any upstream allocation.
                self.places.pop(key)
                task = self.launch(key, slot, payload, headers, recover=False)
        return await asyncio.shield(task)

    def _cancelled(self, key):
        return (
            self.db.execute(
                "SELECT 1 FROM cancelled_starts WHERE key=?", (key,)
            ).fetchone()
            is not None
        )

    async def cancel_start(self, raw_key):
        key = ticket_key(raw_key)
        async with self.lock:
            # Persist before examining the job, including cancellation arriving
            # before a delayed HTTP start. Never free a possibly occupied slot.
            self.db.execute(
                "DELETE FROM cancelled_starts WHERE created < ? AND key NOT IN (SELECT key FROM starts WHERE state != 'ended')",
                (time.time() - 86400,),
            )
            if (
                not self._cancelled(key)
                and self.db.execute("SELECT COUNT(*) FROM cancelled_starts").fetchone()[
                    0
                ]
                >= 2048
            ):
                raise HTTPException(503, "Call cancellation storage is full.")
            self.db.execute(
                "INSERT OR IGNORE INTO cancelled_starts VALUES (?,?)",
                (key, time.time()),
            )
            self.db.commit()
            self.places.pop(key, None)
            row = self._row(key)
            if row and row[4] != "ended" and key not in self.jobs:
                self.launch(
                    key, row[0], json.loads(row[2]), json.loads(row[3]), recover=True
                )
        return {"cancelled": True, "cleanup_pending": bool(row and row[4] != "ended")}

    def launch(self, key, slot, payload, headers, *, recover):
        task = asyncio.create_task(
            self._start(key, slot, payload, headers, recover=recover)
        )
        self.jobs[key] = task

        def done(task):
            self.jobs.pop(key, None)
            if not task.cancelled():
                task.exception()

        task.add_done_callback(done)
        return task

    async def _start(self, key, slot, payload, headers, *, recover):
        headers = dict(headers)
        direct = headers.pop("_router_direct", None) == "1"
        start_path = "/api/facetime/direct/start" if direct else "/api/sessions"
        recover_path = (
            "/api/facetime/direct/recover" if direct else "/api/sessions/recover"
        )
        path = recover_path if recover else start_path
        try:
            try:
                response = await self.clients[slot].post(
                    path, json=payload, headers=headers
                )
            except httpx.HTTPError:
                # Recovery never allocates another session, including after a
                # lost response or router process restart.
                response = await self.clients[slot].post(
                    recover_path, json=payload, headers=headers
                )
            value = response.json()
            sid = value.get("id") if response.is_success else None
            if sid is not None and not re.fullmatch(r"[a-f0-9]{24}", sid):
                raise ValueError("Invalid upstream session identity")
            # No suspension between checking the tombstone and recording active
            # ownership below, except this intentional authenticated cleanup.
            cancelled = self._cancelled(key)
            if sid and cancelled:
                session_key = value.get("session_key")
                if not session_key:
                    raise ValueError("Missing cleanup capability")
                closed = await self.clients[slot].delete(
                    "/api/sessions/" + sid, headers={"x-session-key": session_key}
                )
                if not (closed.is_success or closed.status_code in (404, 410)):
                    raise ValueError("Cleanup not confirmed")
                async with self.lock:
                    self.db.execute(
                        "UPDATE starts SET state='ended',sid=? WHERE key=?", (sid, key)
                    )
                    self.db.execute("DELETE FROM routes WHERE sid=?", (sid,))
                    self.db.commit()
                    self.checked = float("-inf")
                return 410, {"detail": "This call start was cancelled."}
            async with self.lock:
                if sid:
                    self.db.execute(
                        "UPDATE starts SET state='active',sid=? WHERE key=?", (sid, key)
                    )
                    self.db.execute(
                        "INSERT OR REPLACE INTO routes VALUES (?,?)", (sid, slot)
                    )
                elif response.status_code in (
                    400,
                    401,
                    403,
                    404,
                    409,
                    410,
                    422,
                    428,
                    429,
                ):
                    self.db.execute(
                        "UPDATE starts SET state='ended' WHERE key=?", (key,)
                    )
                else:
                    self.db.execute(
                        "UPDATE starts SET state='uncertain' WHERE key=?", (key,)
                    )
                self.db.commit()
                self.checked = float("-inf")
            return response.status_code, value
        except (httpx.HTTPError, ValueError):
            async with self.lock:
                self.db.execute(
                    "UPDATE starts SET state='uncertain' WHERE key=?", (key,)
                )
                self.db.commit()
            raise HTTPException(
                503, "Call start is being reconciled. Keep your place and retry."
            ) from None

    async def reconcile(self):
        """Recover only persisted ambiguous starts; never allocate on a timer."""
        async with self.lock:
            rows = list(
                self.db.execute(
                    "SELECT key,slot,payload,headers FROM starts WHERE state IN ('starting','uncertain') OR (state='active' AND key IN (SELECT key FROM cancelled_starts))"
                )
            )
            tasks = [
                self.launch(
                    key, slot, json.loads(body), json.loads(headers), recover=True
                )
                for key, slot, body, headers in rows
                if key not in self.jobs
            ]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def slot_for(self, sid):
        row = self.db.execute("SELECT slot FROM routes WHERE sid=?", (sid,)).fetchone()
        if row is None:
            raise HTTPException(404, "Session not found")
        return row[0]

    async def snapshot(self):
        async with self.lock:
            await self.refresh()
            base = next((h for h in self.health if h.get("status") == "ok"), {})
            reserved = {
                r[0]
                for r in self.db.execute(
                    "SELECT slot FROM starts WHERE state IN ('starting','active','uncertain')"
                )
            }
            available = sum(
                self.free(h) and i not in reserved for i, h in enumerate(self.health)
            )
            return {
                **base,
                "status": "ok" if base else "unavailable",
                "avatarforever_ready": any(
                    h.get("avatarforever_ready") for h in self.health
                ),
                "active_session": available == 0,
                "capacity": len(self.clients),
                "available_slots": available,
                "active_calls": sum(bool(h.get("active_session")) for h in self.health),
                "queue_waiting": sum(p.slot is None for p in self.places.values()),
                "session_limit_seconds": 300,
            }

    async def close(self):
        self.closed = True
        if self.jobs:
            await asyncio.gather(*list(self.jobs.values()), return_exceptions=True)
        await asyncio.gather(*(c.aclose() for c in self.clients))
        self.db.close()
