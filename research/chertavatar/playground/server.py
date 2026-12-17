"""Private loopback service. Exactly one worker owns the model and its hooks."""

import asyncio
import fcntl
import io
import json
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
import uuid
import wave
from collections import deque
from concurrent.futures import Future
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import psutil
import pynvml as nv
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from protocol import (
    BLOCK,
    BLOCKS,
    DEFAULT_CUT,
    MODELS,
    PROMPT_MODES,
    TICKS,
    gap_summary,
    restart,
    timeline,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "replay"))
sys.path.insert(0, str(REPO))
from live_voice import live_settings, provider
from research.chertavatar.phase2 import WINDOWS

WORK = REPO / "runs/playground"
FS = 1920
jobs = queue.Queue(maxsize=1)
runs = {}
guard = threading.RLock()
samples = deque(maxlen=80)
status = {"phase": "Loading model", "active": None, "error": None}


def voice_source():
    clip = next(
        Path.home().glob(
            "milo-handoff-20261213/ChertAvatar-Milo-*/lab/outputs/qual-v2-media/clip-01.mp4"
        )
    )
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(clip),
            "-ac",
            "1",
            "-ar",
            "48000",
            "-f",
            "s16le",
            "-",
        ]
    )
    return np.frombuffer(raw, "<i2")[: 150 * FS]


def monitor():
    while True:
        mem = nv.nvmlDeviceGetMemoryInfo(device)
        util = nv.nvmlDeviceGetUtilizationRates(device)
        ram = psutil.virtual_memory()
        with guard:
            samples.append(
                {
                    "gpu": util.gpu,
                    "vram": round(mem.used / 2**30, 2),
                    "cpu": psutil.cpu_percent(),
                    "ram": round(ram.used / 2**30, 1),
                    "at": round(time.time(), 2),
                }
            )
        time.sleep(0.35)


conversation = None


async def render_live(*args):
    result = Future()
    jobs.put_nowait((result, args))
    return await asyncio.wrap_future(result)


def render_recorded(renderer, job):
    started = time.monotonic()
    gaps = []

    def publish(block, data):
        gaps.extend(block["gaps"])
        with guard:
            job["packets"].append(data)
            block["resources"] = samples[-1] if samples else None
            job["blocks"].append(block)
            job["summary"] = gap_summary(gaps, job["cut"])

    renderer.generate(job["mode"], job["cut"], started, publish)


def worker():
    global conversation
    try:
        import torch
        from renderer import Renderer

        renderer = Renderer(REPO, voice)
        if provider() == "gpt-live":
            live_settings()
        else:
            from conversation import Conversation

            conversation = Conversation()
        with torch.inference_mode():
            renderer.configure(2)
    except Exception as exc:  # noqa: BLE001 - isolate GPU failures at the worker boundary
        traceback.print_exc()
        status.update(phase="Offline", error=f"Initialization failed: {exc}")
        return
    status.update(phase="Ready")
    while True:
        job = jobs.get()
        if isinstance(job, tuple):
            future, args = job
            try:
                if future.set_running_or_notify_cancel():
                    future.set_result(renderer.continuous(*args))
            except Exception as exc:  # noqa: BLE001 - propagate renderer failures
                future.set_exception(exc)
            finally:
                jobs.task_done()
                del job, args, future
            continue
        try:
            render_recorded(renderer, job)
        except Exception as exc:  # noqa: BLE001 - isolate GPU failures at the worker boundary
            traceback.print_exc()
            job["error"] = str(exc) or type(exc).__name__
        finally:
            with guard:
                job["done"] = True
                status.update(phase="Ready", active=None)
            jobs.task_done()
            del job


@asynccontextmanager
async def lifespan(app):
    global device, voice
    WORK.mkdir(parents=True, exist_ok=True)
    lock = (Path.home() / ".chertavatar-gpu0.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    nv.nvmlInit()
    device = nv.nvmlDeviceGetHandleByIndex(0)
    if nv.nvmlDeviceGetComputeRunningProcesses(device):
        raise RuntimeError("GPU 0 is in use. No model was loaded.")
    status.update(
        gpu=nv.nvmlDeviceGetName(device),
        capacity=round(nv.nvmlDeviceGetMemoryInfo(device).total / 2**30, 1),
        host_ram=round(psutil.virtual_memory().total / 2**30, 1),
    )
    voice = voice_source()
    for fn in [monitor, worker]:
        threading.Thread(target=fn, daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


@app.middleware("http")
async def private(request: Request, call_next):
    if request.method == "POST" and (
        request.headers.get("x-playground") != "1"
        or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"
    ):
        return Response(status_code=403)
    result = await call_next(request)
    result.headers["Cache-Control"] = "no-store"
    result.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    result.headers["X-Frame-Options"] = "DENY"
    return result


@app.get("/recent")
def recent():
    with guard:
        return [
            {k: v for k, v in job.items() if k != "packets"}
            for job in runs.values()
            if job["done"] and not job["error"]
        ]


def validate(cut):
    if cut and not 40 <= cut <= 119:
        raise HTTPException(422, "Choose a cut from 1.60 to 4.76 seconds")


@app.get("/config")
def config():
    return {
        "models": {
            **MODELS,
            **{
                name: [
                    "Checkpoint 16 + 7 · Paired H.264"
                    if name == "paired7"
                    else f"Checkpoint 16 + {look}",
                    f"Interruptible 16-tick segments with {look} ticks of future audio.",
                ]
                for name, look in WINDOWS.items()
            },
        },
        "promptOnly": list(WINDOWS),
        "provider": provider(),
        "defaultCut": DEFAULT_CUT,
        "ticks": TICKS,
        "block": BLOCK,
        "blocks": BLOCKS,
    }


@app.get("/status")
def health():
    with guard:
        return dict(**status, samples=list(samples))


@app.get("/portrait")
def portrait():
    return FileResponse(REPO / "realtime/demo-avatars/call07.png")


@app.get("/audio/{cut}")
def audio(cut: int):
    validate(cut)
    data = io.BytesIO()
    with wave.open(data, "wb") as w:
        w.setparams((1, 2, 48000, 0, "NONE", ""))
        w.writeframes(timeline(voice, cut, FS)[: TICKS * FS].tobytes())
    return Response(data.getvalue(), media_type="audio/wav")


@app.post("/run/{mode}/{cut}")
def launch(mode: str, cut: int):
    validate(cut)
    if mode not in MODELS:
        raise HTTPException(404, "Unknown mode")
    with guard:
        if status["phase"] != "Ready":
            raise HTTPException(409, status["phase"])
        if len(runs) >= 24:
            runs.pop(next(iter(runs)))
        key = uuid.uuid4().hex
        job = {
            "id": key,
            "mode": mode,
            "cut": cut,
            "resume": restart(cut),
            "blocks": [],
            "packets": [],
            "done": False,
            "summary": None,
            "error": None,
        }
        runs[key] = job
        status.update(phase="Rendering", active=key)
        jobs.put_nowait(job)
        return {"id": key}


@app.get("/run/{key}")
def progress(key: str):
    with guard:
        if key not in runs:
            raise HTTPException(404, "Run no longer cached")
        return {
            k: list(v) if k == "blocks" else v
            for k, v in runs[key].items()
            if k != "packets"
        }


@app.get("/stream/{key}")
def stream(key: str):
    with guard:
        if key not in runs:
            raise HTTPException(404, "This run expired. Generate another clip.")
        job = runs[key]

    def packets():
        # One length-prefixed JSON header and a sequence of JPEGs per block.
        for i in range(BLOCKS):
            while True:
                with guard:
                    if i < len(job["blocks"]):
                        data = job["packets"][i]
                        info = {
                            "block": job["blocks"][i],
                            "summary": job["summary"],
                            "size": len(data),
                        }
                        break
                    if job["done"]:
                        info = {"error": job["error"] or "Incomplete render"}
                        break
                time.sleep(0.04)
            header = json.dumps(info, allow_nan=False).encode()
            yield len(header).to_bytes(4, "big") + header
            if "error" in info:
                return
            yield data

    return StreamingResponse(packets(), media_type="application/octet-stream")


@app.websocket("/call/{mode}")
async def live_call(
    socket: WebSocket, mode: str, h264: bool = False, buffered: bool = False
):
    # Microphone data is private to this same-origin, loopback-only WebSocket.
    if (
        socket.headers.get("origin") != "http://" + socket.headers.get("host", "")
        or (mode not in MODELS and mode not in WINDOWS)
        # WebCodecs reopens the decoder for each live packet. Dependent
        # suffixes work only with the continuous decoder in Prompt.
        or mode in {"prior", "paired7"}
    ):
        await socket.close(code=1008)
        return
    await socket.accept()
    selected = provider()
    if socket.query_params.get("provider", "local") != selected:
        await socket.close(
            code=1008, reason="Voice changed. Refresh before starting a call."
        )
        return
    if selected == "local" and conversation is None and status["phase"] == "Ready":
        await socket.close(code=1013, reason="Restart the service to load local voice.")
        return
    with guard:
        admitted = status["phase"] == "Ready"
        if admitted:
            status.update(phase="In conversation")
    if not admitted:
        await socket.close(code=1013, reason="Renderer busy")
        return
    try:
        from call import Call
        from renderer import encode_live

        settings = live_settings() if selected == "gpt-live" else None
        await Call(socket, mode, h264, render_live, encode_live, buffered=buffered).run(
            conversation, settings
        )
    except WebSocketDisconnect:
        pass
    except Exception:  # noqa: BLE001 - keep the resident worker available after disconnects
        traceback.print_exc()
        if socket.client_state.name == "CONNECTED":
            await socket.close(code=1011, reason="Call failed. Check the VM log.")
    finally:
        with guard:
            status.update(phase="Ready", active=None)


prompt_voice = None


async def make_prompt(mode, text, fixture_ms=None, *, legacy_schedule=False):
    global prompt_voice
    from prompt import PacedClip, PromptCall, prepare_prompt
    from renderer import encode_live

    if fixture_ms is not None:
        # A silent lead-in replaces the question. No voice API or synthesis.
        call = PromptCall(
            mode,
            render_live,
            encode_live,
            np.zeros(fixture_ms * 48, "<i2"),
            legacy_schedule=legacy_schedule,
        )
        source = PacedClip(call, voice)
    else:
        if prompt_voice is None:
            from conversation import PromptVoice

            prompt_voice = conversation or await asyncio.to_thread(PromptVoice)
        pcm = prepare_prompt(await asyncio.to_thread(prompt_voice.speak, text))
        call = PromptCall(mode, render_live, encode_live, pcm)
        if provider() == "gpt-live":
            from gpt_live_trial.agent import LiveAgent

            source = LiveAgent(live_settings(), call)
        else:
            from call import LocalVoice

            source = LocalVoice(call, conversation)

    async def report():
        while True:
            status.update(phase=call.phase)
            await asyncio.sleep(0.15)

    progress_task = asyncio.create_task(report())
    try:
        async with asyncio.timeout(110):
            return await call.record(source)
    finally:
        progress_task.cancel()
        await asyncio.gather(progress_task, return_exceptions=True)


@app.websocket("/prompt/{mode}")
async def spoken_prompt(socket: WebSocket, mode: str):
    if (
        socket.headers.get("origin") != "http://" + socket.headers.get("host", "")
        or (mode not in PROMPT_MODES and mode not in WINDOWS)
    ):
        await socket.close(code=1008)
        return
    await socket.accept()
    try:
        event = await asyncio.wait_for(socket.receive_json(), 8)
    except (WebSocketDisconnect, TimeoutError, ValueError):
        return
    if not isinstance(event, dict):
        await socket.close(code=1008)
        return
    # Retain the former policy only as a fixed-input benchmark control.
    legacy = event.get("legacySchedule", False)
    if type(legacy) is not bool or (
        legacy and (mode != "two" or event.get("provider") != "fixture")
    ):
        await socket.close(code=1008, reason="Invalid benchmark control.")
        return
    fixture_ms = None
    if event.get("provider") == "fixture":
        fixture_ms = event.get("startMs")
        if (
            type(fixture_ms) is not int
            or not 1000 <= fixture_ms <= 10000
            or fixture_ms % 20
        ):
            await socket.close(code=1008, reason="Invalid replay offset or mode.")
            return
    elif event.get("provider") != provider():
        await socket.close(code=1008, reason="Voice changed. Refresh the page.")
        return
    text = event.get("text")
    if fixture_ms is None and (
        not isinstance(text, str) or not 1 <= len(text.strip()) <= 240
    ):
        await socket.close(code=1008, reason="Enter a prompt of 1 to 240 characters.")
        return
    with guard:
        admitted = status["phase"] == "Ready"
        if admitted:
            status.update(phase="Preparing prompt")
    if not admitted:
        await socket.close(code=1013, reason="Renderer busy")
        return
    job = asyncio.create_task(
        make_prompt(
            mode,
            text.strip() if fixture_ms is None else None,
            fixture_ms,
            legacy_schedule=legacy,
        )
    )
    disconnect = asyncio.create_task(socket.receive())
    try:
        done, _ = await asyncio.wait(
            [job, disconnect], return_when=asyncio.FIRST_COMPLETED
        )
        if disconnect in done:
            return
        meta, movie = job.result()
        status.update(phase="Sending replay")
        await socket.send_json(meta)
        await socket.send_bytes(movie)
        await socket.close()
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001 - do not expose prompt text or provider payloads
        print("Prompt failed", type(exc).__name__)
        if socket.client_state.name == "CONNECTED":
            reason = (
                "No reply in time. Try a shorter question."
                if isinstance(exc, TimeoutError)
                else "Could not generate a reply. Check voice access and retry."
            )
            if isinstance(exc, ValueError):
                reason = "Use a short spoken prompt under 20 seconds."
            await socket.close(code=1011, reason=reason)
    finally:
        job.cancel()
        disconnect.cancel()
        await asyncio.gather(job, disconnect, return_exceptions=True)
        with guard:
            status.update(phase="Ready", active=None)


app.mount("/", StaticFiles(directory=HERE / "web", html=True))

if __name__ == "__main__":
    os.umask(0o077)
    os.environ.update(
        CHERT_JOB="playground",
        CHERT_OUTPUT=str(WORK),
        CHERT_ASSETS=str(Path.home() / "chert-study-inputs"),
        CUDA_VISIBLE_DEVICES="0",
        AVATAR_RESOLUTION="512x384",
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
    )
    os.environ["PYTHONPATH"] = os.pathsep.join([str(REPO), str(HERE.parent / "replay")])
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=18771,
        access_log=False,
        ws_max_size=16384,
        ws_per_message_deflate=False,
    )
