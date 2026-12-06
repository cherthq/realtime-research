import asyncio
from types import SimpleNamespace

from fastapi import FastAPI
import httpx

from realtime.app import StartRequest
from gpt_live_trial.recovery import install_start_recovery


def test_legacy_private_api_recovers_one_call_and_rejects_reuse():
    async def scenario():
        app = FastAPI()
        manager = SimpleNamespace(sessions={})
        allocations = 0

        @app.post("/api/sessions")
        async def start(body: StartRequest):
            nonlocal allocations
            allocations += 1
            await asyncio.sleep(0.01)
            manager.sessions["call"] = SimpleNamespace(ended=False)
            return {
                "id": "call",
                "session_key": "test",
                "connection": {"token": "fixture"},
            }

        receipts = install_start_recovery(app, manager)
        assert install_start_recovery(app, manager) is receipts
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test"
        ) as client:
            headers = {"x-start-key": "c" * 64}
            payload = {"avatar_id": "call07", "model_id": "avatarforever"}
            assert (
                await client.post(
                    "/api/sessions/recover", headers=headers, json=payload
                )
            ).status_code == 410
            first, duplicate = await asyncio.gather(
                *(
                    client.post("/api/sessions", headers=headers, json=payload)
                    for _ in range(2)
                )
            )
            recovered = await client.post(
                "/api/sessions/recover", headers=headers, json=payload
            )
            assert (
                first.status_code
                == duplicate.status_code
                == recovered.status_code
                == 201
            )
            assert first.json() == duplicate.json() == recovered.json()
            assert allocations == 1
            assert (
                await client.post(
                    "/api/sessions/recover",
                    headers=headers,
                    json={**payload, "avatar_id": "call03"},
                )
            ).status_code == 409
            manager.sessions["call"].ended = True
            assert (
                await client.post(
                    "/api/sessions/recover", headers=headers, json=payload
                )
            ).status_code == 410
            assert allocations == 1
        await receipts.close()

    asyncio.run(scenario())
