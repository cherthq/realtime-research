"""Screen scheduling deadlines with real queue code and a virtual clock.

Use measured per-segment budgets. This cannot measure a GPU, media quality,
a remote provider or phone latency.
"""

import argparse
import asyncio
import csv
import itertools
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from call import Call
from realtime.contracts import FRAME_SAMPLES as FS
from realtime.contracts import HEIGHT, WIDTH
from realtime.scripts.resume_replay import VirtualLoop
from realtime.streaming import GeneratedBatch
from research.chertavatar.phase2.stream import ACTIVE_RESERVE, REPLACE_RESERVE


async def simulate(
    phase, mode, packet_ms, compute, lead, margin, transport=0, challenge="normal"
):
    output = []
    origin = asyncio.Event()
    start = end = delay = None
    gaps = []
    blocks = []
    serial = 0
    hitch = False
    high_water = 0

    async def render(audio, _, first, onset, last, request=None):
        nonlocal serial, hitch
        count = len(audio.pcm) // FS
        ticks = audio.sample_start // FS
        sec = compute[0] if (ticks - 25) % 32 == 0 or not request else compute[1]
        if ticks < 57:
            sec = min(sec, 0.45 if ticks else 0.32)
        if challenge == "gpu" and audio.response_id == "s" and not hitch:
            sec += 0.12
            hitch = True
        serial += 1
        await asyncio.sleep(sec)
        frames = np.broadcast_to(np.uint8(0), (count, HEIGHT, WIDTH, 3))

        def make(s):
            return GeneratedBatch(replace(audio, sample_start=s), frames, sec)

        if request is None:
            return make(audio.sample_start)
        return tuple(make(child.position - count * FS) for child in request.children)

    async def deliver(item, packet, requested):
        nonlocal start, end, delay, high_water
        await asyncio.sleep(transport)
        now = time.monotonic()
        if not origin.is_set():
            start = end = now
            origin.set()
        if now - end > 1e-5:
            gaps.append((now - end) * 1000)
        at = max(end, now)
        a = item.batch.audio
        if item.speech_samples:
            output.append(a.pcm[: item.speech_samples].copy())
            if delay is None:
                delay = at - start - when
        n = len(item.batch.frames)
        end = at + n * 0.04
        high_water = max(high_water, end - now)
        blocks.append((at, a.sample_start // FS, n))

    async def playback():
        await origin.wait()
        while True:
            at, t, n = blocks[-1]
            now = time.monotonic()
            if at > now:
                at, t, n = next(z for z in reversed(blocks) if z[0] <= now)
            w.progress(t + min(n, int((now - at) * 25 + 1e-7)))
            await asyncio.sleep(0.12 if challenge == "receipt" else 0.02)

    async def encode(fn, *args):
        if fn is w.encode:
            await asyncio.sleep(0.025 if w.interruptible else 0.045)
            return None, None
        return set()

    w = Call(
        None, "stream7" if mode == "queue7" else mode, True, render, lambda *_: None
    )
    w.deliver = deliver
    if w.interruptible:
        w.runner.allow_replacement = mode != "queue7"
        w.runner.active_reserve = lead
        w.runner.replace_reserve = margin
    when = 3.2 + phase * 0.04
    samples = np.random.default_rng(17).integers(
        -5000, 5000, 3 * 48000 + 314, dtype=np.int16
    )
    with patch.object(asyncio, "to_thread", encode):
        tasks = [
            asyncio.create_task(coro)
            for coro in (playback(), w.runner.generate(), w.publish())
        ]
        try:
            await asyncio.wait_for(origin.wait(), 3)
            await asyncio.sleep(when)
            epoch = w.buffer.begin("s")
            stride = 48000 * packet_ms // 1000
            first = time.monotonic()
            for i in range(0, len(samples), stride):
                data = samples[i : i + stride]
                w.buffer.append("s", epoch, data)
                if challenge == "provider":
                    # One 300 ms network hold, then release packets in order.
                    due = (i + stride) / 48000
                    if 1.0 <= due < 1.30:
                        due = 1.30
                    await asyncio.sleep(max(0, first + due - time.monotonic()))
                else:
                    await asyncio.sleep(packet_ms / 1000)
            w.buffer.finish("s", epoch)
            while w.response_active and time.monotonic() < start + 15:
                await asyncio.sleep(0.04)
            if w.response_active or delay is None:
                raise RuntimeError("Unfinished response")
        finally:
            w.closed = True
            for t in tasks:
                t.cancel()
            for r in await asyncio.gather(*tasks, return_exceptions=True):
                if isinstance(r, Exception):
                    raise r
    assert np.array_equal(np.concatenate(output), samples)
    return {
        "phase": phase,
        "challenge": challenge,
        "mode": mode,
        "packet_ms": packet_ms,
        "front": compute[0],
        "suffix": compute[1],
        "active_reserve": lead,
        "replace_reserve": margin,
        "transport": transport,
        "wait_ms": round(delay * 1000, 2),
        "stalls_ms": round(sum(gaps), 2),
        "late": getattr(w.runner, "stats", {}).get("late_branch", 0),
        "rollbacks": getattr(w.runner, "stats", {}).get("replaced", 0),
        "evaluations": serial,
        "max_sent_ms": round(1000 * high_water, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    scan = parser.add_mutually_exclusive_group()
    scan.add_argument("--grid", action="store_true")
    scan.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    options = [("two", 0.0, 0.0), ("stream7", ACTIVE_RESERVE, REPLACE_RESERVE)]
    if args.grid:
        options = [options[0], ("stream7", 0.22, 0.095)]
        options += [
            ("stream7", a, b)
            for a, b in itertools.product((0.1, 0.14, 0.3, 0.5), (0.08, 0.14, 0.21))
        ]
    challenges = ("normal",)
    if args.stress:
        options.append(("queue7", ACTIVE_RESERVE, REPLACE_RESERVE))
        challenges = ("normal", "gpu", "provider", "receipt")
    loop = VirtualLoop()
    try:
        with (
            patch.object(time, "monotonic", loop.time),
            args.output.open("x", newline="") as stream,
        ):
            writer = None
            for mode, lead, margin in options:
                for phase, packet, profile, transport, challenge in itertools.product(
                    range(32),
                    (100, 20),
                    [(0.57, 0.46), (0.61, 0.5)],
                    (0.0, 0.04),
                    challenges,
                ):
                    row = loop.run_until_complete(
                        simulate(
                            phase,
                            mode,
                            packet,
                            profile,
                            lead,
                            margin,
                            transport,
                            challenge,
                        )
                    )
                    if writer is None:
                        writer = csv.DictWriter(stream, list(row))
                        writer.writeheader()
                    writer.writerow(row)
    finally:
        loop.close()


if __name__ == "__main__":
    main()
