"""Real Node callback -> loopback HTTP -> Python owner, no external services."""

import asyncio
import hmac
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
from types import SimpleNamespace as NS

from fastapi import FastAPI, HTTPException
import pytest
import uvicorn

from facetime_runtime.api import install
from facetime_runtime.test_owner import Backend


@pytest.mark.skipif(
    shutil.which("node") is None,
    reason="Node is needed for the real callback transport",
)
def test_node_callback_private_http_round_trip(tmp_path):
    async def run():
        app = FastAPI()
        manager = NS(admission_guard=None)
        secret = secrets.token_hex(32)

        def authorize(request):
            if not hmac.compare_digest(
                request.headers.get("x-avatar-config-token", ""), secret
            ):
                raise HTTPException(401)
            if request.headers.get("origin"):
                raise HTTPException(403)

        backend = Backend()
        shutdown = install(
            app,
            manager,
            NS(authorize_selection=authorize),
            None,
            tmp_path / "owner",
            "fixture-project",
            backend=backend,
        )
        backend.owner = app.state.facetime_owner
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        sock.setblocking(False)
        server = uvicorn.Server(
            uvicorn.Config(app, log_level="error", access_log=False, lifespan="off")
        )
        serving = asyncio.create_task(server.serve(sockets=[sock]))
        process = None
        module = (
            Path(__file__).resolve().parents[1] / "facetime/byor-handler.mjs"
        ).as_uri()
        code = """
import assert from 'node:assert/strict';
import { createByorHandler } from MODULE;
const handler=createByorHandler({origin:process.env.BYOR_TEST_ORIGIN,token:process.env.BYOR_TEST_TOKEN});
assert.equal(await handler.health(),'available');
const now=Date.now();
const call={operation_id:'op',project_id:'fixture-project',line_id:'line',call_id:'call',request_id:'request',
 deadline_at:now+4000,prepare_deadline_at:now+3500,maximum_session_expires_at:now+600000,media:{audio:true,video:true}};
const context={remaining_ms:3000,signal:new AbortController().signal};
const responses=await Promise.all([handler.prepare(call,context),handler.prepare(call,context)]);
assert.equal(responses[0].action,'accept');assert.deepEqual(responses[0],responses[1]);
assert.equal(await handler.health(),'unavailable');
const reference=responses[0].session_ref;
const recovery={session_ref:reference,acceptance:'unknown',authoritative_terminal:false,cancel_requested:false};
assert.deepEqual(await handler.recover(call,recovery),{settled:true,cleanup:'pending',session_ref:reference});
const event={event_id:'end',transition:'ended'};
assert.deepEqual(await handler.lifecycle(call,event,recovery),{acknowledged:true});
assert.deepEqual(await handler.lifecycle(call,event,recovery),{acknowledged:true});
assert.deepEqual(await handler.recover(call,recovery),{settled:true,cleanup:'clean',session_ref:reference});
assert.equal(await handler.health(),'available');
console.log('callback-round-trip-passed');
""".replace("MODULE", json.dumps(module))
        try:
            async with asyncio.timeout(5):
                while not server.started:
                    if serving.done():
                        await serving
                    await asyncio.sleep(0.01)
            env = {
                **os.environ,
                "BYOR_TEST_TOKEN": secret,
                "BYOR_TEST_ORIGIN": f"http://127.0.0.1:{sock.getsockname()[1]}",
            }
            process = await asyncio.create_subprocess_exec(
                shutil.which("node"),
                "--input-type=module",
                "-e",
                code,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(process.communicate(), 10)
            assert process.returncode == 0, stderr.decode()
            assert stdout.decode().strip() == "callback-round-trip-passed"
            assert backend.allocations == 1 and backend.closes == 1
            assert not backend.owner.store.pending()
        finally:
            if process is not None and process.returncode is None:
                process.kill()
                await process.wait()
            server.should_exit = True
            await serving
            sock.close()
            await shutdown()

    asyncio.run(run())
