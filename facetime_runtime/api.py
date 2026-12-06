"""Authenticated loopback-side BYOR owner API, enabled only by explicit config."""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, HTTPException, Request

from .backend import Backend
from .owner import Conflict, Owner, Store, validate_call


def install(
    app, manager, configuration, settings, directory, project_id, *, backend=None
):
    if not configuration or not project_id or not hasattr(manager, "admission_guard"):
        raise RuntimeError(
            "BYOR requires current manager, private configuration and project scope"
        )
    if getattr(app.state, "facetime_owner", None):
        raise RuntimeError("BYOR owner already installed")
    store = Store(directory)
    owner = Owner(
        store, backend or Backend(manager, app.state.voices, configuration, settings)
    )
    previous = manager.admission_guard

    def guard():
        if previous:
            previous()
        try:
            owner.check_admission()
        except Conflict:
            raise HTTPException(
                409, "A FaceTime operation still owns the call slot"
            ) from None

    manager.admission_guard = guard
    app.state.facetime_owner = owner
    router = APIRouter(prefix="/api/facetime/byor")

    def authorize(request):
        configuration.authorize_selection(request)

    async def body(request):
        authorize(request)
        raw = bytearray()
        async for part in request.stream():
            raw.extend(part)
            if len(raw) > 16384:
                raise HTTPException(413, "BYOR request too large")
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError()
            call = validate_call(data.get("call"))
            if call["project_id"] != project_id:
                raise HTTPException(403, "Wrong FaceTime project")
            return data, call
        except (ValueError, TypeError):
            raise HTTPException(422, "Invalid BYOR request") from None

    def context(data):
        c = data.get("context", {})
        if not isinstance(c, dict) or set(c) - {
            "session_ref",
            "authoritative_terminal",
            "acceptance",
            "cancel_requested",
        }:
            raise HTTPException(422, "Invalid recovery context")
        if any(
            k in c and type(c[k]) is not bool
            for k in ("authoritative_terminal", "cancel_requested")
        ):
            raise HTTPException(422, "Invalid recovery flags")
        if c.get("acceptance", "unknown") not in ("unknown", "accept", "decline"):
            raise HTTPException(422, "Invalid acceptance")
        if "session_ref" in c and (
            not isinstance(c["session_ref"], str)
            or not 1 <= len(c["session_ref"]) <= 256
        ):
            raise HTTPException(422, "Invalid session reference")
        return c

    @router.get("/health")
    async def health(request: Request):
        authorize(request)
        return {"status": await owner.health()}

    @router.post("/prepare")
    async def prepare(request: Request):
        data, call = await body(request)
        if set(data) != {"call", "remaining_ms"}:
            raise HTTPException(422, "Invalid preparation request")
        try:
            return await owner.prepare(call, remaining_ms=data["remaining_ms"])
        except Conflict:
            raise HTTPException(409, "Conflicting FaceTime operation") from None

    @router.post("/recover")
    async def recover(request: Request):
        data, call = await body(request)
        ctx = context(data)
        if set(data) != {"call", "context"}:
            raise HTTPException(422, "Invalid recovery request")
        try:
            async with asyncio.timeout(2.5):
                return await owner.recover(call, ctx)
        except TimeoutError:
            return {"settled": False, "cleanup": "unknown"}
        except Conflict:
            raise HTTPException(409, "Conflicting FaceTime operation") from None

    @router.post("/lifecycle")
    async def lifecycle(request: Request):
        data, call = await body(request)
        ctx = context(data)
        if set(data) != {"call", "event", "context"}:
            raise HTTPException(422, "Invalid lifecycle request")
        try:
            async with asyncio.timeout(2.5):
                return await owner.lifecycle(call, data["event"], ctx)
        except TimeoutError:
            return {"acknowledged": False}
        except Conflict:
            raise HTTPException(409, "Conflicting FaceTime event") from None
        except ValueError:
            raise HTTPException(422, "Invalid lifecycle event") from None

    app.router.routes[:0] = router.routes

    async def shutdown():
        try:
            await owner.close()
        finally:
            manager.admission_guard = previous

    return shutdown
