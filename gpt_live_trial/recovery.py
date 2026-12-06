"""Call-start recovery for private serving packages predating the public API."""

from inspect import signature

from fastapi import APIRouter, Header, HTTPException

from realtime.app import StartRequest
from realtime.start_receipts import StartReceipts


def install_start_recovery(app, manager):
    if getattr(app.state, "start_receipts", None) is not None:
        return app.state.start_receipts
    # Only adapt the known legacy endpoint. Unknown intermediate APIs should fail
    # a deployment preflight instead of silently losing idempotency.
    if any(route.path == "/api/sessions/recover" for route in app.routes):
        raise RuntimeError("Recovery endpoint exists without its receipt lifecycle")
    original = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/sessions" and "POST" in route.methods
    )
    if list(signature(original).parameters) != ["body"]:
        raise RuntimeError("Unsupported private session API; run compatibility checks")
    receipts = StartReceipts()
    app.state.start_receipts = receipts
    routes = APIRouter()

    async def result(body, key, recover):
        response = await receipts.run(
            key, body.model_dump(), None if recover else lambda: original(body)
        )
        session = manager.sessions.get(response["id"])
        if session is None or session.ended:
            raise HTTPException(410, "That call has ended. Start a new call.")
        return response

    @routes.post("/api/sessions", status_code=201)
    async def start(body: StartRequest, x_start_key: str = Header(default="")):
        if not x_start_key:
            return await original(body)
        return await result(body, x_start_key, False)

    @routes.post("/api/sessions/recover", status_code=201)
    async def recover(body: StartRequest, x_start_key: str = Header(default="")):
        return await result(body, x_start_key, True)

    app.router.routes[:0] = routes.routes
    return receipts
