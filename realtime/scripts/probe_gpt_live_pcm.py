"""Bounded voice-only cadence probe. Never joins a call or allocates a GPU.

Records provider PCM before any silence detection, resampling or avatar adapter.
Use an ignored private output directory. This incurs one bounded provider session.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from collections import Counter
import json
import os
from pathlib import Path
import time

import numpy as np
from websockets.asyncio.client import connect

RATE = 24000
FRAME = 480


async def probe(env_file: Path, output: Path, seconds: int):
    from dotenv import dotenv_values

    values = dotenv_values(env_file)
    key = values.get("OPENAI_API_KEY") or values.get("openai_api_key")
    if not key:
        raise ValueError("Provider key missing from supplied private configuration")
    output.mkdir(parents=True, exist_ok=False)
    events, packets, actions = Counter(), [], []
    total, remainder, quiet_frames, voiced_frames = 0, b"", 0, 0
    failure = None
    async with connect(
        "wss://api.openai.com/v1/live/sessions",
        additional_headers={"Authorization": "Bearer " + key},
        open_timeout=10,
        close_timeout=2,
        max_size=2**20,
        max_queue=64,
    ) as ws:
        lock = asyncio.Lock()

        async def send(kind, **fields):
            async with lock:
                await ws.send(json.dumps({"type": kind, **fields}))

        await send(
            "session.start",
            session={
                "model": "gpt-live-1.1",
                "instructions": "This is an isolated audio timing test. Listen quietly until instructed to speak. Do not greet or make any sound yet.",
                "audio": {
                    "format": {"type": "audio/pcm", "rate": RATE},
                    "output": {"voice": "marin"},
                },
                "delegation": {"type": "client", "acknowledgement_delay_ms": 800},
            },
        )
        ready = json.loads(await asyncio.wait_for(ws.recv(), 15))
        if ready.get("type") != "session.started":
            raise RuntimeError("Provider did not start diagnostic session")
        start = time.monotonic()
        pcm_path = output / "provider24.pcm"
        pcm_path.touch(mode=0o600)
        with pcm_path.open("wb") as pcm:

            async def receive():
                nonlocal total, remainder, quiet_frames, voiced_frames
                async for raw in ws:
                    received = time.monotonic() - start
                    event = json.loads(raw)
                    kind = event.get("type", "unknown")
                    events[kind] += 1
                    if kind == "error" or kind == "session.closed":
                        raise RuntimeError("Provider ended diagnostic session")
                    if kind != "session.output_audio.delta":
                        continue
                    data = base64.b64decode(event["delta"], validate=True)
                    if len(data) % 2:
                        raise ValueError("Provider supplied partial PCM sample")
                    samples = len(data) // 2
                    packets.append(
                        {
                            "received_s": received,
                            "sample_start": total,
                            "samples": samples,
                            "event_fields": sorted(event),
                        }
                    )
                    total += samples
                    pcm.write(data)
                    remainder += data
                    while len(remainder) >= FRAME * 2:
                        block, remainder = (
                            remainder[: FRAME * 2],
                            remainder[FRAME * 2 :],
                        )
                        raw_pcm = np.frombuffer(block, "<i2").astype(np.float32)
                        voiced = bool(np.mean(raw_pcm * raw_pcm) > 48**2)
                        voiced_frames += voiced
                        quiet_frames += not voiced

            async def microphone():
                silence = base64.b64encode(bytes(FRAME * 2)).decode()
                for index in range(seconds * 50):
                    await asyncio.sleep(max(0, start + index / 50 - time.monotonic()))
                    await send("session.input_audio.append", audio=silence)

            async def instructions():
                for due, sentence in [
                    (8, "Testing one two three."),
                    (22, "The camera and microphone are ready."),
                ]:
                    await asyncio.sleep(max(0, start + due - time.monotonic()))
                    actions.append(
                        {
                            "sent_s": time.monotonic() - start,
                            "type": "request_short_speech",
                        }
                    )
                    await send(
                        "session.instructions.append",
                        delegation_id=None,
                        content=f"Say exactly '{sentence}' once now, then remain completely silent until another instruction.",
                    )

            receiver = asyncio.create_task(receive())
            feeder = asyncio.create_task(microphone())
            director = asyncio.create_task(instructions())
            deadline = asyncio.create_task(asyncio.sleep(seconds))
            try:
                pending = {receiver, feeder, director, deadline}
                while pending:
                    done, pending = await asyncio.wait(
                        pending, return_when=asyncio.FIRST_COMPLETED
                    )
                    for task in done:
                        await task
                        if task is receiver:
                            raise RuntimeError(
                                "Provider stream ended before probe deadline"
                            )
                    if deadline in done:
                        break
            except Exception as exc:
                failure = type(exc).__name__
            finally:
                for task in [receiver, feeder, director, deadline]:
                    task.cancel()
                results = await asyncio.gather(
                    receiver, feeder, director, deadline, return_exceptions=True
                )
                if any(isinstance(x, Exception) for x in results) and failure is None:
                    failure = "TaskFailure"
        elapsed = time.monotonic() - start
    gaps = [
        (b["received_s"] - a["received_s"]) * 1000 for a, b in zip(packets, packets[1:])
    ]
    summary = {
        "scope": "raw provider cadence; no avatar, RTC, native bridge or phone",
        "duration_s": elapsed,
        "model": "gpt-live-1.1",
        "voice": "marin",
        "provider_audio_s": total / RATE,
        "packets": len(packets),
        "quiet_audio_s": quiet_frames / 50,
        "voiced_audio_s": voiced_frames / 50,
        "packet_gap_p95_ms": float(np.percentile(gaps, 95)) if gaps else None,
        "packet_gap_max_ms": max(gaps) if gaps else None,
        "first_packet_s": packets[0]["received_s"] if packets else None,
        "last_packet_s": packets[-1]["received_s"] if packets else None,
        "failure": failure,
        "event_types": dict(events),
    }
    (output / "receipt.json").write_text(
        json.dumps(
            {"summary": summary, "actions": actions, "packets": packets}, indent=2
        )
    )
    os.chmod(output / "receipt.json", 0o600)
    print(json.dumps(summary))
    if failure or not packets:
        raise RuntimeError("Diagnostic incomplete; see private receipt")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env-file", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seconds", type=int, default=40, choices=range(30, 61))
    args = p.parse_args()
    asyncio.run(probe(args.env_file, args.output, args.seconds))


if __name__ == "__main__":
    main()
