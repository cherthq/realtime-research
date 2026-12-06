"""One admission endpoint for multiple loopback avatar workers; no media relay."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager, suppress
import json
import hmac
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, HTTPException, Request
from starlette.background import BackgroundTask
from starlette.responses import JSONResponse, StreamingResponse
import uvicorn

from .access import DemoAccess, COOKIE, TTL
from .slot_router import SlotRouter


def create_gateway(
    origins, database, *, token="", allowed_origins=(), transport=None, direct_token=""
):
    if direct_token and len(direct_token) < 32:
        raise ValueError("Direct-room admission requires a server configuration token")
    for origin in origins:
        u = urlsplit(origin)
        if u.scheme != "http" or u.hostname != "127.0.0.1" or u.path:
            raise ValueError("Worker endpoints must be loopback HTTP origins")
    router = SlotRouter(origins, Path(database), token=token, transport=transport)
    access = DemoAccess(token)
    allowed_origins = set(allowed_origins)
    allowed_hosts = {"127.0.0.1", "localhost", "::1"} | {
        urlsplit(o).hostname for o in allowed_origins
    }

    async def reconciliation():
        while True:
            await router.reconcile()
            await asyncio.sleep(3)

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(reconciliation())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            await router.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.router = router

    @app.middleware("http")
    async def boundary(request, call_next):
        if request.url.hostname not in allowed_hosts:
            return JSONResponse({"detail": "Host not allowed"}, status_code=400)
        origin = request.headers.get("origin")
        same_origin = f"{request.url.scheme}://{request.url.netloc}"
        if request.headers.get("sec-fetch-site") == "cross-site" or (
            origin and origin not in allowed_origins and origin != same_origin
        ):
            return JSONResponse(
                {"detail": "Cross-origin access denied"}, status_code=403
            )
        if (
            request.url.path.startswith("/api/")
            and request.url.path != "/api/access"
            and not access.authenticated(
                request.cookies.get(COOKIE, ""),
                request.headers.get("authorization", ""),
            )
        ):
            return JSONResponse({"detail": "Access token required"}, status_code=401)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/api/access")
    async def status(request: Request):
        return dict(
            required=bool(token),
            authenticated=access.authenticated(request.cookies.get(COOKIE, "")),
            queue_required=True,
            capacity=len(origins),
            session_limit_seconds=300,
        )

    @app.post("/api/access")
    async def login(request: Request):
        if not token:
            return dict(required=False, authenticated=True, queue_required=True)
        body = await request.json()
        ticket = access.login(str(body.get("token", "")))
        if ticket is None:
            raise HTTPException(401, "Incorrect access code")
        response = JSONResponse(
            dict(required=True, authenticated=True, queue_required=True)
        )
        response.set_cookie(
            COOKIE,
            ticket,
            max_age=TTL,
            httponly=True,
            samesite="strict",
            path="/api",
            secure=request.url.scheme == "https",
        )
        return response

    @app.delete("/api/access")
    async def logout(request: Request):
        access.logout(request.cookies.get(COOKIE, ""))
        response = JSONResponse(
            dict(
                required=bool(token), authenticated=not bool(token), queue_required=True
            )
        )
        response.delete_cookie(COOKIE, path="/api")
        return response

    @app.get("/api/health")
    async def health():
        return await router.snapshot()

    @app.api_route("/api/queue", methods=["GET", "POST", "DELETE"])
    async def queue(request: Request):
        key = request.headers.get("x-queue-key", "")
        if request.method == "DELETE":
            return await router.leave(key)
        return await router.visit(key, join=request.method == "POST")

    async def body_bytes(request, limit=14 * 1024 * 1024):
        data = bytearray()
        async for part in request.stream():
            data.extend(part)
            if len(data) > limit:
                raise HTTPException(413, "Request too large")
        return bytes(data)

    async def start(request, recover):
        if request.headers.get("origin") and any(
            request.headers.get(k)
            for k in ("x-avatar-config-token", "x-character-id", "x-chert-line-id")
        ):
            raise HTTPException(
                403, "Use a server-side SDK connection for character selection"
            )
        raw = await body_bytes(request, 4096)
        try:
            payload = json.loads(raw)
        except ValueError:
            raise HTTPException(400, "Invalid JSON") from None
        if (
            not isinstance(payload, dict)
            or payload.get("model_id") != "avatarforever"
            or payload.get("mode") != "voice_diagnostic"
        ):
            raise HTTPException(422, "Select an avatar for a live call")
        for name in ("avatar_id", "voice_profile_id"):
            if payload.get(name) is not None and (
                not isinstance(payload[name], str) or len(payload[name]) > 128
            ):
                raise HTTPException(422, "Invalid avatar or voice selection")
        for name in (
            "x-call-source",
            "x-character-id",
            "x-chert-line-id",
            "x-avatar-config-token",
        ):
            if len(request.headers.get(name, "")) > 512:
                raise HTTPException(400, "Invalid call selector")
        key = request.headers.get("x-queue-key") or request.headers.get(
            "x-start-key", ""
        )
        code, result = await router.start(
            key, payload, dict(request.headers), recover=recover
        )
        return JSONResponse(result, status_code=code)

    @app.post("/api/sessions")
    async def create(request: Request):
        return await start(request, False)

    @app.post("/api/sessions/recover")
    async def recover(request: Request):
        return await start(request, True)

    @app.post("/api/call-start/cancel")
    async def cancel_start(request: Request):
        return await router.cancel_start(request.headers.get("x-start-key", ""))

    async def direct_start(request, recover):
        if not direct_token:
            raise HTTPException(409, "Direct-room transport is not enabled")
        if request.headers.get("origin"):
            raise HTTPException(403, "Use a server-side SDK connection")
        supplied = request.headers.get("x-avatar-config-token", "")
        if not hmac.compare_digest(supplied.encode(), direct_token.encode()):
            raise HTTPException(401, "Configuration authorization required")
        from facetime_runtime.direct import DirectRequest
        from pydantic import ValidationError

        try:
            payload = DirectRequest.model_validate_json(
                await body_bytes(request, 4096)
            ).model_dump()
        except ValidationError:
            raise HTTPException(422, "Invalid CLI room binding") from None
        for name in ("x-call-source", "x-character-id", "x-chert-line-id"):
            if len(request.headers.get(name, "")) > 512:
                raise HTTPException(400, "Invalid call selector")
        key = request.headers.get("x-queue-key") or request.headers.get(
            "x-start-key", ""
        )
        code, result = await router.start(
            key, payload, dict(request.headers), recover=recover, direct=True
        )
        return JSONResponse(result, status_code=code)

    @app.post("/api/facetime/direct/start")
    async def create_direct(request: Request):
        return await direct_start(request, False)

    @app.post("/api/facetime/direct/recover")
    async def recover_direct(request: Request):
        return await direct_start(request, True)

    @app.api_route(
        "/{path:path}", methods=["GET", "POST", "DELETE", "PUT", "PATCH", "HEAD"]
    )
    async def proxy(path: str, request: Request):
        path = "/" + path
        if path.startswith("/api/facetime/direct/"):
            raise HTTPException(404, "Unknown direct-room operation")
        match = re.match(r"^/api/sessions/([a-f0-9]{24})(?:/|$)", path)
        slot = router.slot_for(match[1]) if match else 0
        if path.startswith("/api/sessions/") and not match:
            raise HTTPException(404, "Session not found")
        # Configuration writes go to one process; the two workers read the same
        # versioned store when pinning each new call. Call logs share SQLite.
        headers = {
            k: v
            for k, v in request.headers.items()
            if k
            in (
                "content-type",
                "x-session-key",
                "x-avatar-config-token",
                "x-character-id",
                "x-chert-line-id",
                "x-call-source",
                "last-event-id",
                "range",
                "if-none-match",
            )
        }
        if path == "/api/avatar-config" or path.startswith("/api/avatar-config/"):
            if request.headers.get("origin"):
                raise HTTPException(403, "Use the dashboard configuration connection")
            # Configuration has its own server-to-server authority. Never
            # replace it with the router's ordinary demo access credential.
            headers["authorization"] = request.headers.get("authorization", "")
        client = router.clients[slot]
        upstream = client.build_request(
            request.method,
            path,
            params=request.query_params,
            content=await body_bytes(request),
            headers=headers,
        )
        try:
            result = await client.send(upstream, stream=True)
        except httpx.HTTPError:
            raise HTTPException(
                503, "The selected worker is temporarily unavailable"
            ) from None
        response_headers = {
            k: v
            for k, v in result.headers.items()
            if k
            in (
                "content-type",
                "content-length",
                "content-range",
                "content-encoding",
                "accept-ranges",
                "etag",
                "content-disposition",
            )
        }
        # Streaming avoids buffering SSE, recordings and large image responses.
        return StreamingResponse(
            result.aiter_raw(),
            status_code=result.status_code,
            headers=response_headers,
            background=BackgroundTask(result.aclose),
        )

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="append", required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18837)
    parser.add_argument("--origin", action="append", default=[])
    args = parser.parse_args()
    # A second router process must not create its own in-memory offer queue.
    import fcntl

    args.database.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = args.database.with_suffix(".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    app = create_gateway(
        args.worker,
        args.database,
        token=os.environ.get("DEMO_ACCESS_TOKEN", ""),
        allowed_origins=args.origin,
        direct_token=os.environ.get("CHERT_AVATAR_CONFIG_TOKEN", "")
        if os.environ.get("CHERT_DIRECT_ROOM_ENABLED") == "1"
        else "",
    )
    uvicorn.run(
        app, host="127.0.0.1", port=args.port, proxy_headers=False, access_log=False
    )


if __name__ == "__main__":
    main()
