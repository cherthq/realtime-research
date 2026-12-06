"""Persistent, single-owner BYOR lifecycle, independent of media implementation.

The backend must bind its resource identity durably BEFORE creating external
resources. It must prove cleanup, not infer it from an ended flag or HTTP status.
Reconciliation never repeats preparation. Unknown recovery keeps admission closed.
"""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import secrets
import sqlite3
import stat
import time


class Conflict(ValueError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def validate_call(call):
    fields = {
        "operation_id",
        "project_id",
        "line_id",
        "call_id",
        "request_id",
        "deadline_at",
        "prepare_deadline_at",
        "maximum_session_expires_at",
        "media",
    }
    if (
        not isinstance(call, dict)
        or not fields <= set(call)
        or set(call) - fields - {"character_id", "video_profile"}
    ):
        raise ValueError("Invalid call fields")
    for key in ("operation_id", "project_id", "line_id", "call_id", "request_id"):
        if (
            not isinstance(call[key], str)
            or not 1 <= len(call[key]) <= 200
            or any(ord(c) < 32 for c in call[key])
        ):
            raise ValueError("Invalid call identity")
    for key in ("deadline_at", "prepare_deadline_at", "maximum_session_expires_at"):
        if type(call[key]) is not int or not 0 < call[key] < 2**53:
            raise ValueError("Invalid call deadline")
    if (
        not call["prepare_deadline_at"]
        <= call["deadline_at"]
        < call["maximum_session_expires_at"]
    ):
        raise ValueError("Inconsistent call deadlines")
    if (
        not isinstance(call["media"], dict)
        or set(call["media"]) != {"audio", "video"}
        or call["media"]["audio"] is not True
        or type(call["media"]["video"]) is not bool
    ):
        raise ValueError("Invalid call media")
    if "character_id" in call and (
        not isinstance(call["character_id"], str)
        or not 1 <= len(call["character_id"]) <= 80
    ):
        raise ValueError("Invalid character selection")
    if call.get("video_profile", "standard") not in ("standard", "constrained"):
        raise ValueError("Invalid video profile")
    return json.loads(canonical(call))


class Store:
    """Private SQLite journal plus an OS lock; one application process per store."""

    def __init__(self, directory):
        self.path = Path(directory).absolute()
        self.path.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = self.path.lstat()
        if not stat.S_ISDIR(info.st_mode) or self.path.is_symlink():
            raise ValueError("Private state directory required")
        if os.name != "nt" and (info.st_uid != os.getuid() or info.st_mode & 0o077):
            raise ValueError("State directory must be owned by this user with mode 700")
        lock = self.path / "owner.lock"
        if lock.is_symlink():
            raise ValueError("Invalid owner lock")
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        self.fd = os.open(lock, flags, 0o600)
        self.db = None
        try:
            if os.name == "nt":
                import msvcrt

                if os.fstat(self.fd).st_size == 0:
                    os.write(self.fd, b"0")
                os.lseek(self.fd, 0, os.SEEK_SET)
                msvcrt.locking(self.fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            database = self.path / "operations.sqlite3"
            if database.exists() and (database.is_symlink() or not database.is_file()):
                raise ValueError("Invalid operation store")
            # Establish private permissions before SQLite opens the file.
            dbfd = os.open(database, flags, 0o600)
            os.close(dbfd)
            if os.name != "nt":
                info = database.stat()
                if info.st_uid != os.getuid() or info.st_mode & 0o077:
                    raise ValueError("Operation store must be private")
            self.db = sqlite3.connect(database, isolation_level=None)
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("PRAGMA journal_mode=DELETE")
            self.db.execute("""CREATE TABLE IF NOT EXISTS operations (
                id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, call TEXT NOT NULL,
                phase TEXT NOT NULL, boot TEXT NOT NULL, binding TEXT,
                cancelled INTEGER NOT NULL DEFAULT 0, reason TEXT)""")
            if "recovery_plan" not in {
                row[1] for row in self.db.execute("PRAGMA table_info(operations)")
            }:
                self.db.execute("ALTER TABLE operations ADD COLUMN recovery_plan TEXT")
            self.db.execute("""CREATE TABLE IF NOT EXISTS events (
                operation TEXT NOT NULL, event TEXT NOT NULL, transition TEXT NOT NULL,
                PRIMARY KEY(operation,event))""")
            self.boot = secrets.token_hex(16)
            # Do not treat process-local task loss as resource cleanup.
            self.db.execute(
                "UPDATE operations SET phase='uncertain' WHERE phase != 'closed'"
            )
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def get(self, operation):
        row = self.db.execute(
            "SELECT id,fingerprint,call,phase,boot,binding,cancelled,reason,recovery_plan FROM operations WHERE id=?",
            (operation,),
        ).fetchone()
        if not row:
            return None
        out = dict(
            zip(
                (
                    "id",
                    "fingerprint",
                    "call",
                    "phase",
                    "boot",
                    "binding",
                    "cancelled",
                    "reason",
                    "recovery_plan",
                ),
                row,
            )
        )
        out["call"] = json.loads(out["call"])
        out["binding"] = json.loads(out["binding"]) if out["binding"] else None
        out["recovery_plan"] = (
            json.loads(out["recovery_plan"]) if out["recovery_plan"] else None
        )
        return out

    def pending(self):
        return [
            r[0]
            for r in self.db.execute(
                "SELECT id FROM operations WHERE phase != 'closed'"
            )
        ]

    def checked(self, call):
        row = self.get(call["operation_id"])
        if (
            row
            and row["fingerprint"]
            != hashlib.sha256(canonical(call).encode()).hexdigest()
        ):
            raise Conflict("Operation payload changed")
        return row

    def create(self, call, phase, recovery_plan=None):
        self.db.execute(
            "INSERT INTO operations(id,fingerprint,call,phase,boot,recovery_plan) VALUES(?,?,?,?,?,?)",
            (
                call["operation_id"],
                hashlib.sha256(canonical(call).encode()).hexdigest(),
                canonical(call),
                phase,
                self.boot,
                canonical(recovery_plan) if recovery_plan else None,
            ),
        )

    def update(self, operation, **fields):
        if not fields or set(fields) - {"phase", "binding", "cancelled", "reason"}:
            raise ValueError("Invalid update")
        if "binding" in fields:
            fields["binding"] = canonical(fields["binding"])
        self.db.execute(
            "UPDATE operations SET "
            + ",".join(k + "=?" for k in fields)
            + " WHERE id=?",
            (*fields.values(), operation),
        )

    def event(self, operation, event):
        previous = self.db.execute(
            "SELECT transition FROM events WHERE operation=? AND event=?",
            (operation, event["event_id"]),
        ).fetchone()
        if previous and previous[0] != event["transition"]:
            raise Conflict("Event payload changed")
        self.db.execute(
            "INSERT OR IGNORE INTO events VALUES(?,?,?)",
            (operation, event["event_id"], event["transition"]),
        )


class Owner:
    """Backend: available(), prepare(call, bind, recovery_plan=...), describe,
    cleanup(binding), recover(binding, recovery_plan=...).

    An optional synchronous recovery_plan() snapshots resident resources before
    journaling/preparation, without allocating. Other backend operations are
    async. Cleanup requires verified absence; recovery also proves settlement
    of the former owner. A missing binding is not proof that it stopped.
    """

    def __init__(self, store, backend, *, clock=lambda: time.time() * 1000):
        self.store, self.backend, self.clock = store, backend, clock
        self.gate = asyncio.Lock()
        self.current = ContextVar("facetime_operation", default=None)
        self.jobs, self.cleanups = {}, {}
        self.stopping = False

    async def health(self):
        if self.stopping or self.store.pending():
            return "unavailable"
        try:
            return "available" if await self.backend.available() else "unavailable"
        except Exception:
            return "unknown"

    def check_admission(self):
        """Called synchronously under the existing manager's reservation lock."""
        pending = self.store.pending()
        if self.stopping or (pending and pending != [self.current.get()]):
            raise Conflict("A FaceTime operation still owns admission")

    def _bind(self, operation, binding):
        row = self.store.get(operation)
        if (
            row["boot"] != self.store.boot
            or row["phase"] != "preparing"
            or row["binding"] is not None
        ):
            raise Conflict("Operation cannot bind another resource")
        if (
            not isinstance(binding, dict)
            or not isinstance(binding.get("session_ref"), str)
            or not binding["session_ref"]
        ):
            raise ValueError("Missing session identity")
        self.store.update(operation, binding=binding)

    async def _run(self, call):
        operation = call["operation_id"]
        token = self.current.set(operation)
        try:
            await self.backend.prepare(
                call,
                lambda binding: self._bind(operation, binding),
                recovery_plan=self.store.get(operation)["recovery_plan"],
            )
            row = self.store.get(operation)
            if row["binding"] is None:
                self.store.update(operation, phase="uncertain")
                raise RuntimeError("Backend omitted resource binding")
            if row["cancelled"] or self.clock() >= min(
                call["deadline_at"], call["prepare_deadline_at"]
            ):
                self.store.update(
                    operation, cancelled=1, reason="preparation_cancelled"
                )
            else:
                self.store.update(operation, phase="ready")
                return
        except BaseException as error:
            # Only exception type, never provider bodies, tokens or user content.
            self.store.update(operation, cancelled=1, reason=type(error).__name__)
        finally:
            self.current.reset(token)
        await self._cleanup(operation)

    async def _cleanup(self, operation):
        row = self.store.get(operation)
        if row["phase"] == "closed":
            return True
        if row["phase"] == "uncertain" and row["boot"] == self.store.boot:
            return False
        if row["boot"] != self.store.boot:
            # The backend must establish old-process settlement as well as absence.
            clean = await self.backend.recover(
                row["binding"], recovery_plan=row["recovery_plan"]
            )
        elif row["binding"] is None:
            # Same process, completed preparation, durable bind precedes effects.
            clean = True
        else:
            self.store.update(operation, phase="closing")
            try:
                clean = await self.backend.cleanup(row["binding"])
            except Exception:
                clean = False
        if clean:
            self.store.update(operation, phase="closed")
        return bool(clean)

    def _request_cancel(self, operation, reason):
        previous = self.store.get(operation)
        self.store.update(operation, cancelled=1, reason=reason)
        task = self.jobs.get(operation)
        if task and not task.done():
            if not previous["cancelled"]:
                task.cancel()
        elif previous["phase"] != "closed":
            cleaning = self.cleanups.get(operation)
            if cleaning is None or cleaning.done():
                cleaning = asyncio.create_task(self._cleanup(operation))
                self.cleanups[operation] = cleaning
                cleaning.add_done_callback(
                    lambda task: task.exception() if not task.cancelled() else None
                )

    async def prepare(self, call, *, remaining_ms):
        call = validate_call(call)
        if type(remaining_ms) not in (int, float) or not 0 < remaining_ms <= 30000:
            return {"action": "decline"}
        deadline = min(
            self.clock() + remaining_ms,
            call["deadline_at"],
            call["prepare_deadline_at"],
        )
        operation = call["operation_id"]
        try:
            async with asyncio.timeout(max(0, (deadline - self.clock()) / 1000)):
                async with self.gate:
                    row = self.store.checked(call)
                    if not row:
                        unavailable = (
                            self.stopping
                            or self.store.pending()
                            or not await self.backend.available()
                        )
                        self.store.create(
                            call,
                            "closed"
                            if unavailable or self.clock() >= deadline
                            else "preparing",
                            recovery_plan=self.backend.recovery_plan()
                            if not unavailable
                            and hasattr(self.backend, "recovery_plan")
                            else None,
                        )
                        row = self.store.get(operation)
                        if row["phase"] == "preparing":
                            self.jobs[operation] = asyncio.create_task(self._run(call))
                    if (
                        row["phase"] == "closed"
                        or row["cancelled"]
                        or row["boot"] != self.store.boot
                    ):
                        return {"action": "decline"}
        except TimeoutError:
            if self.store.checked(call) is None:
                self.store.create(call, "closed")
            return {"action": "decline"}
        task = self.jobs.get(operation)
        try:
            if task and not task.done():
                await asyncio.wait(
                    {task}, timeout=max(0, (deadline - self.clock()) / 1000)
                )
            row = self.store.get(operation)
            if self.clock() >= deadline or (task and not task.done()):
                if row["phase"] != "offered":
                    self._request_cancel(operation, "prepare_deadline")
                return {"action": "decline"}
            if row["phase"] not in ("ready", "offered") or row["cancelled"]:
                return {"action": "decline"}
            decision = await self.backend.describe(row["binding"])
            if self.clock() >= deadline or self.store.get(operation)["cancelled"]:
                if row["phase"] != "offered":
                    self._request_cancel(operation, "late_decision")
                return {"action": "decline"}
            # A returned offer may already be accepted centrally even if this
            # HTTP caller loses its response. A later duplicate prepare cannot
            # revoke it; explicit cancel/terminal recovery owns that decision.
            self.store.update(operation, phase="offered")
            return decision
        except asyncio.CancelledError:
            if self.store.get(operation)["phase"] != "offered":
                self._request_cancel(operation, "request_cancelled")
            raise
        except Exception:
            if self.store.get(operation)["phase"] != "offered":
                self._request_cancel(operation, "decision_failed")
            return {"action": "decline"}

    async def recover(self, call, context):
        call = validate_call(call)
        operation = call["operation_id"]
        cancel = (
            context.get("authoritative_terminal") is True
            or context.get("cancel_requested") is True
        )
        async with self.gate:
            row = self.store.checked(call)
            if row is None:
                if context.get("session_ref") or context.get("acceptance") == "accept":
                    self.store.create(call, "uncertain")
                    if context.get("session_ref"):
                        self.store.update(
                            operation, binding={"session_ref": context["session_ref"]}
                        )
                    return {
                        "settled": False,
                        "cleanup": "unknown",
                        **(
                            {"session_ref": context["session_ref"]}
                            if context.get("session_ref")
                            else {}
                        ),
                    }
                if cancel:
                    # Fence a not-yet-started prepare with a persistent tombstone.
                    self.store.create(call, "closed")
                    return {"settled": True, "cleanup": "clean"}
                return {"settled": False, "cleanup": "unknown"}
            binding = row["binding"]
            reference = binding.get("session_ref") if binding else None
            if context.get("session_ref") and context["session_ref"] != reference:
                raise Conflict("Session reference changed")
            if cancel and row["phase"] != "closed":
                self._request_cancel(operation, "terminal_or_cancelled")
        task = self.jobs.get(operation)
        if task and not task.done():
            return {
                "settled": False,
                "cleanup": "pending",
                **({"session_ref": reference} if reference else {}),
            }
        row = self.store.get(operation)
        if row["phase"] != "closed" and (row["cancelled"] or cancel):
            cleaning = self.cleanups.get(operation)
            if cleaning is None or cleaning.done():
                cleaning = asyncio.create_task(self._cleanup(operation))
                self.cleanups[operation] = cleaning
            # The HTTP adapter applies its own bound without cancelling teardown.
            try:
                await asyncio.shield(cleaning)
            except Exception:
                pass
            row = self.store.get(operation)
        settled = row["phase"] == "closed" or (
            row["boot"] == self.store.boot
            and row["phase"] in ("ready", "offered", "closing")
        )
        return {
            "settled": settled,
            "cleanup": "clean"
            if row["phase"] == "closed"
            else "pending"
            if settled
            else "unknown",
            **({"session_ref": reference} if reference else {}),
        }

    async def lifecycle(self, call, event, context):
        call = validate_call(call)
        if (
            not isinstance(event, dict)
            or set(event) != {"event_id", "transition"}
            or not isinstance(event["event_id"], str)
            or not 1 <= len(event["event_id"]) <= 200
        ):
            raise ValueError("Invalid lifecycle event")
        if event["transition"] not in {
            "started",
            "ended",
            "failed",
            "cancelled",
            "reconciled_terminal",
        }:
            raise ValueError("Invalid lifecycle transition")
        row = self.store.checked(call)
        if row is None:
            return {"acknowledged": False}
        self.store.event(call["operation_id"], event)
        if event["transition"] != "started":
            context = {**context, "authoritative_terminal": True}
        await self.recover(call, context)
        return {"acknowledged": True}

    async def close(self):
        self.stopping = True
        for operation in self.store.pending():
            self._request_cancel(operation, "owner_shutdown")
        await asyncio.gather(*self.jobs.values(), return_exceptions=True)
        for operation in self.store.pending():
            try:
                await self._cleanup(operation)
            except Exception:
                pass
        await asyncio.gather(*self.cleanups.values(), return_exceptions=True)
        self.store.close()
