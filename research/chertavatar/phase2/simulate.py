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
from research.chertavatar.phase2 import RenderAborted
from research.chertavatar.phase2.stream import ACTIVE_RESERVE, REPLACE_RESERVE


async def simulate(
    phase,
    mode,
    packet_ms,
    compute,
    lead,
    margin,
    transport=0,
    challenge="normal",
    continuation_lead=4,
    deadline_guard=False,
    tune=None,
    codec_ms=None,
    trace=None,
    projection=None,
    horizon=15,
    arrival_audit=None,
):
    output = []
    origin = asyncio.Event()
    start = end = delay = None
    gaps = []
    blocks = []
    serial = 0
    hitch = False
    high_water = 0
    exposed = 0
    # Repeat the three existing disruptions together, with the same fixed
    # transfer time for all policies. Only the continuation spike varies.
    later = challenge.startswith("later")
    combined = challenge.startswith("combined") or later
    receipt = 0.12 if combined or challenge == "receipt" else 0.02
    spike_at, spike = 2, 0
    if later:
        # Confirmation changes the receipt cadence and the delayed packet.
        receipt = 0.10
        spike_at, spike = int(challenge.removeprefix("later")), 120
    elif combined:
        spike = int(challenge.removeprefix("combined"))
    elif challenge.startswith("wire"):
        spike = int(challenge.removeprefix("wire"))

    async def render(audio, _, first, onset, last, request=None):
        nonlocal serial, hitch
        count = len(audio.pcm) // FS
        ticks = audio.sample_start // FS
        # A shifted silent checkpoint starts its own front/suffix clock.
        front = (
            getattr(request.parent, "front", (ticks - 25) % 32 == 0)
            if request
            else True
        )
        sec = compute[0] if front else compute[1]
        if ticks < 57:
            sec = min(sec, 0.45 if ticks else 0.32)
        if (combined or challenge == "gpu") and audio.response_id == "s" and not hitch:
            sec += 0.12
            hitch = True
        serial += 1
        if mode == "standby7":
            # Aborts may be delayed by GPU work that has already been issued.
            for part in range(6):
                await asyncio.sleep(sec / 6)
                if request.stop is not None and request.stop.is_set():
                    raise RenderAborted
        else:
            await asyncio.sleep(sec)
        frames = np.broadcast_to(np.uint8(0), (count, HEIGHT, WIDTH, 3))

        def make(s):
            return GeneratedBatch(replace(audio, sample_start=s), frames, sec)

        if request is None:
            return make(audio.sample_start)
        return tuple(make(child.position - count * FS) for child in request.children)

    async def deliver(item, packet, requested):
        nonlocal start, end, delay, high_water, exposed
        # Delay a spoken continuation exactly once. The first onset is
        # unchanged, so lost continuity cannot masquerade as slower startup.
        extra = 0.0
        if item.speech_samples and len(output) + 1 == spike_at:
            extra = spike / 1000
        if item.speech_samples and output:
            # If cancellation arrives between handoff and the previous packet's
            # end, an extra speech packet is already irrevocable. Count only
            # that previous packet's actual playback, never a preceding gap.
            at, _, n = blocks[-1]
            exposed += max(0, at + n * 0.04 - max(at, time.monotonic()))
        if arrival_audit is not None:
            sent = time.monotonic()
            receipt = w.runner.published // FS if w.interruptible else None
        await asyncio.sleep(transport + extra)
        now = time.monotonic()
        if arrival_audit is not None:
            # A trailing idle send can be cancelled as the turn ends.
            # Audit only packets that really arrived.
            arrival_audit.append(
                {
                    "tick": item.batch.audio.sample_start // FS,
                    "part": len(output) + 1 if item.speech_samples else 0,
                    "sent": sent,
                    "needed": end,
                    "progress": receipt,
                    "available": now,
                }
            )
        if not origin.is_set():
            start = end = now
            origin.set()
        if now - end > 1e-5:
            gaps.append((now - end) * 1000)
        at = max(end, now)
        a = item.batch.audio
        if item.speech_samples:
            prefix = getattr(item, "speech_offset", 0)
            if prefix and (output or np.any(a.pcm[:prefix])):
                raise RuntimeError("Listening time inside a response")
            output.append(a.pcm[prefix : prefix + item.speech_samples].copy())
            if delay is None:
                delay = at - start - when + prefix / 48000
        n = len(item.batch.frames)
        if projection:
            edit = projection.accept(a.sample_start // FS)
            if edit:
                n -= len(edit["omit"])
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
            point = t + min(n, int((now - at) * 25 + 1e-7))
            w.progress(projection.progress(point, False) if projection else point)
            await asyncio.sleep(receipt)

    starts = []

    async def encode(fn, *args):
        if fn is w.encode:
            if projection:
                projection.propose(args[0], started=bool(output), stalled=bool(gaps))
            ms = 25 if w.interruptible else 45
            if codec_ms is not None:
                starts.append(
                    (args[0].batch.audio.sample_start, bool(args[0].speech_samples))
                )
                ms = codec_ms
            await asyncio.sleep(ms / 1000)
            return None, None
        return set()

    w = Call(
        None,
        "stream7" if mode in {"queue7", "inset7", "standby7"} else mode,
        True,
        render,
        lambda *_: None,
    )
    w.deliver = deliver
    if projection:
        projection.call = w
    if w.interruptible:
        w.runner.max_listen = 8 if mode == "inset7" else 0
        w.runner.allow_replacement = mode != "queue7"
        w.runner.prepare_idle = mode == "standby7"
        w.runner.continuation_lead = continuation_lead
        w.runner.deadline_guard = deadline_guard
        w.runner.active_reserve = lead
        w.runner.replace_reserve = margin
        if tune:
            tune(w.runner)
    when = 3.2 + phase * 0.04 if trace is None else 3.64 + phase * 0.04 + trace.start
    length = 3 * 48000 + 314 if trace is None else trace.size
    samples = np.random.default_rng(17).integers(-5000, 5000, length, dtype=np.int16)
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
            if trace is not None:
                await trace.feed(w.buffer, epoch, samples, first)
            for i in range(0, len(samples), stride) if trace is None else ():
                data = samples[i : i + stride]
                w.buffer.append("s", epoch, data)
                if combined or challenge == "provider":
                    # One 300 ms network hold, then release packets in order.
                    due = (i + stride) / 48000
                    if 1.0 <= due < 1.30:
                        due = 1.30
                    await asyncio.sleep(max(0, first + due - time.monotonic()))
                else:
                    await asyncio.sleep(packet_ms / 1000)
            w.buffer.finish("s", epoch)
            while w.response_active and time.monotonic() < start + horizon:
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
    if spike and (spike_at < 2 or len(output) < spike_at):
        raise ValueError("Delivery spike did not land on a continuation")
    if not np.array_equal(np.concatenate(output), samples):
        raise RuntimeError("Playback lost or replayed part of the source waveform")
    return {
        **(
            {
                "codec_ms": codec_ms,
                "encodes": len(starts),
                "abandoned": len(starts) - len({s[0] for s in starts}),
                "idle_discard": w.runner.stats.get("encoded_discard", 0),
            }
            if codec_ms is not None
            else {}
        ),
        "phase": phase,
        "challenge": challenge,
        "mode": mode,
        "packet_ms": packet_ms,
        "front": compute[0],
        "suffix": compute[1],
        "active_reserve": lead,
        "replace_reserve": margin,
        "transport": transport,
        "continuation_lead": continuation_lead,
        "deadline_guard": int(deadline_guard),
        "wait_ms": round(delay * 1000, 2),
        "stalls_ms": round(sum(gaps), 2),
        "late": getattr(w.runner, "stats", {}).get("late_branch", 0),
        "rollbacks": getattr(w.runner, "stats", {}).get("replaced", 0),
        "evaluations": serial,
        "max_sent_ms": round(1000 * high_water, 2),
        "exposed_ms": round(1000 * exposed, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    scan = parser.add_mutually_exclusive_group()
    scan.add_argument("--grid", action="store_true")
    scan.add_argument("--stress", action="store_true")
    scan.add_argument("--inset", action="store_true")
    scan.add_argument("--standby", action="store_true")
    scan.add_argument(
        "--combined",
        action="store_true",
        help="Apply the GPU, provider and receipt stresses together on a 40 ms path",
    )
    scan.add_argument(
        "--headroom",
        action="store_true",
        help="Vary continuation lead and the minimum slack for replacing listening",
    )
    scan.add_argument(
        "--later",
        action="store_true",
        help="Repeat with 100 ms receipts and a 120 ms spike on packets 3, 4 or 5",
    )
    scan.add_argument(
        "--jitter",
        action="store_true",
        help="Add one delivery spike to the second speech packet on a 40 ms path",
    )
    scan.add_argument(
        "--commit",
        action="store_true",
        help="Vary the send reserve only for speech continuations after the first word",
    )
    scan.add_argument(
        "--guarded",
        action="store_true",
        help="Test 80 and 120 ms reserves with a sender clock inside the normal receipt bound",
    )
    scan.add_argument(
        "--prefetch",
        action="store_true",
        help="Compare measured front and back times, with strict setup paid or fully hidden",
    )
    args = parser.parse_args()
    options = [("two", 0.0, 0.0), ("stream7", ACTIVE_RESERVE, REPLACE_RESERVE)]
    if args.grid:
        options = [options[0], ("stream7", 0.22, 0.095)]
        options += [
            ("stream7", a, b)
            for a, b in itertools.product((0.1, 0.14, 0.3, 0.5), (0.08, 0.14, 0.21))
        ]
    challenges = ("normal",)
    budgets = [(0.57, 0.46), (0.61, 0.5)]
    transfers = (0.0, 0.04)
    reserves = (4,)
    if args.combined or args.headroom or args.later:
        options.append(("queue7", ACTIVE_RESERVE, REPLACE_RESERVE))
        transfers = (0.04,)
        challenges = ("combined0", "combined40", "combined80", "combined120")
        if args.headroom or args.later:
            # Four ticks of ordinary reserve, then one, two or three more
            # ticks to cover the 120 ms between progress reports. Also allow
            # up to one receipt and a 120 ms spike before accepting a branch.
            options = [
                ("stream7", ACTIVE_RESERVE, REPLACE_RESERVE + extra)
                for extra in (0, 0.12, 0.24)
            ]
            reserves = (4, 5, 6, 7)
            if args.later:
                reserves = (4, 6)
                challenges = ("later3", "later4", "later5")
    if args.jitter:
        options = [
            (arm, ACTIVE_RESERVE, REPLACE_RESERVE)
            for arm in ("stream7", "standby7", "clock80", "clock120")
        ]
        transfers = (0.04,)
        challenges = ("wire40", "wire80", "wire120")
    if args.commit or args.guarded:
        options = [("standby7", ACTIVE_RESERVE, REPLACE_RESERVE)]
        challenges = ("normal", "gpu", "provider", "receipt")
        reserves = (2, 3) if args.guarded else (1, 2, 3, 4)
    if args.prefetch:
        # Rounded H100 medians for working, strict inline and strict with
        # *all* setup hidden. This last budget assumes unlimited free slack.
        # Warm-up, audio arrival, transfer and encoding are unchanged.
        options = [("stream7", ACTIVE_RESERVE, REPLACE_RESERVE)]
        budgets = [(0.545, 0.448), (0.651, 0.448), (0.452, 0.448)]
        challenges = ("normal", "gpu", "provider", "receipt")
    if args.stress or args.inset or args.standby:
        if args.inset or args.standby:
            options = [
                (
                    "inset7" if args.inset else "standby7",
                    ACTIVE_RESERVE,
                    REPLACE_RESERVE,
                )
            ]
        else:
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
                for (
                    phase,
                    packet,
                    profile,
                    transport,
                    challenge,
                    reserve,
                ) in itertools.product(
                    range(32),
                    (100, 20),
                    budgets,
                    transfers,
                    challenges,
                    reserves,
                ):
                    row = loop.run_until_complete(
                        simulate(
                            phase,
                            "standby7" if mode.startswith("clock") else mode,
                            packet,
                            profile,
                            lead,
                            margin,
                            transport,
                            challenge,
                            {"clock80": 2, "clock120": 3}.get(mode, reserve),
                            args.guarded or mode.startswith("clock"),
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
