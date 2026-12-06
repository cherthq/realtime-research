import asyncio

import httpx

import realtime.app as serving
from realtime.config import Settings


def test_health_reuses_transport_and_closes_it_on_shutdown(monkeypatch, tmp_path):
    calls = []
    statuses = iter([200, 503, httpx.ConnectError("unavailable")])

    def respond(request):
        calls.append(request)
        value = next(statuses)
        if isinstance(value, Exception):
            raise value
        return httpx.Response(value)

    transport = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    constructors = []

    def create(**kwargs):
        constructors.append(kwargs)
        return transport

    monkeypatch.setattr(serving.httpx, "AsyncClient", create)
    app = serving.create_app(
        Settings(
            _env_file=None,
            avatar_catalog="demo",
            state_dir=tmp_path,
            livekit_url="wss://livekit.example.test",
        )
    )
    endpoint = next(r.endpoint for r in app.routes if r.path == "/api/health")

    async def run():
        async with app.router.lifespan_context(app):
            assert [(await endpoint())["livekit"] for _ in range(3)] == [
                True,
                False,
                False,
            ]
            assert not transport.is_closed
        assert transport.is_closed

    asyncio.run(run())
    assert len(constructors) == 1
    assert len(calls) == 3
    assert all(str(r.url) == "https://livekit.example.test" for r in calls)
