"""Instrument paired sends. Reproduce the three earlier receipt schedules."""

import argparse
import time
from pathlib import Path
from unittest.mock import patch

from realtime.scripts.resume_replay import VirtualLoop
from research.chertavatar.phase2.simulate import simulate
from research.chertavatar.phase2.stream import ACTIVE_RESERVE, REPLACE_RESERVE

from phase4.shadow import replay

from .intervals import write
from .sender import attach
from .turns import profiles
from .subslot import need, substitute


def schedule(name, rates):
    def hook(r):
        slot = name in ("slot", "slotBound")
        if name in ("inset", "partial80") or slot:
            if r.look != 7:
                raise ValueError("A partial opening requires the full lookahead")
            if name == "inset":
                r.max_listen = 8
                return
        if name.startswith(("aware", "guard", "bound", "partial")) or slot:
            from .sequence import FS

            clock = attach(
                r, 0.16, 0.16, floor="recent", breaker=name.startswith("guard")
            )
            if name == "partial80":
                r.max_listen = 8
            per = 0.08 if name == "partial80" or slot else int(name[5:]) / 1000
            old = r._first_cost

            def estimate(edge, ordinary, listen=0):
                base = old(edge, ordinary, listen)
                source = r.worker.buffer
                if not source.receiving or clock.at is None or clock.valid < 3:
                    return float("inf") if listen else base
                age = min(0.125, max(0.0, time.monotonic() - clock.at))
                now_cost, next_cost = rates[
                    :: 1 if (edge.position // FS - 25) % 32 == 0 else -1
                ]
                return max(
                    base,
                    age
                    + need(
                        (len(source.samples) + listen * FS) / FS,
                        r.look,
                        now_cost,
                        next_cost,
                        per,
                    ),
                )

            if name != "slot":
                r._first_cost = estimate
            if slot:
                original_plan = r._plan

                def decide():
                    return substitute(
                        original_plan(), r, clock, rates, time.monotonic()
                    )

                r._plan = decide
            if name.startswith("bound") or name == "partial80" or slot:
                # A 120 ms extra delay only fits in the lead budget if a
                # normal send takes <= 40 ms. A late completion cannot be
                # undone. Revert to explicit credit for remaining sends.
                deliver = r.worker.deliver
                direct = r._send_wait

                async def watch(item, *args):
                    at = time.monotonic()
                    result = await deliver(item, *args)
                    dt = time.monotonic() - at
                    if dt > 0.160001 or (not item.speech_samples and dt > 0.040001):
                        r._send_wait = fallback
                        r._first_cost = old
                        r.max_listen = 0
                        if slot:
                            r._plan = original_plan
                    return result

                def fallback(item):
                    if item.batch.audio.sample_start - r.published > 4 * FS:
                        return None
                    return direct(item)

                r.worker.deliver = watch
        if name.startswith("recent"):
            clock = attach(r, 0.16, 0.16, floor="recent")
            minimum = int(name[6:]) / 1000
            old = r._first_cost

            def reserve(edge, ordinary, listen=0):
                # The warm-up never admits a speculative word. During a
                # slowdown back off only after seeing delayed progress.
                budget = old(edge, ordinary, listen)
                if clock.valid >= 3 and len(clock.receipts) > 1:
                    dt = clock.receipts[-1][1] - clock.receipts[-2][1]
                    if dt >= 0.075:
                        return max(budget, minimum)
                return budget

            r._first_cost = reserve
        if name in ("deadline", "gated", "safe", "trim", "tight"):
            attach(r, 0.16 if name != "trim" else 0.12, 0.16, floor=name == "gated")
        if name in ("safe", "tight"):
            # The reserved lead is for all planned branches, without consulting
            # future wire delays or the index within the release array.
            r.forecast = lambda tick, load, reserve, available, receiving, listen: (
                max(0.0, load - 0.51)
                + rates[int((tick - 25) % 32 == 16)]
                + (0.32 if name == "safe" else 0.235)
            )

    return hook


def measure(loop, rates, case, trace, phase, mode, transit, stress, look=7):
    events = []
    report = loop.run_until_complete(
        simulate(
            phase,
            f"stream{look}",
            0,
            rates,
            ACTIVE_RESERVE,
            REPLACE_RESERVE,
            transit / 1000,
            stress,
            tune=schedule(mode, rates),
            trace=trace,
            horizon=25,
            arrival_audit=events,
        )
    )
    selected = events[1:]
    stalls = [max(0, x["available"] - x["needed"]) for x in selected]
    backlog = [1000 * (x["needed"] - x["sent"]) for x in selected if x["part"] > 1]
    if abs(report["stalls_ms"] - sum(stalls) * 1000) > 0.04:
        raise ValueError("Arrival audit disagrees with playout")
    gaps = [x["part"] for s, x in zip(stalls, selected, strict=True) if s > 0.00001]
    return {
        "case": case,
        "look": look,
        "phase": phase,
        "mode": mode,
        "transit": transit,
        "stress": stress,
        "first": report["wait_ms"],
        "stall": report["stalls_ms"],
        "total": report["exposed_ms"],
        "max_tail": round(max(backlog, default=0), 3),
        "peak": report["max_sent_ms"],
        "late": report["late"],
        "onset": gaps.count(1),
        "idle": gaps.count(0),
        "continuation": sum(k > 1 for k in gaps),
        "second": gaps.count(2),
        "over_budget": sum(x > 160.01 for x in backlog),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clock", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", nargs="+", default=["rawfour01"])
    p.add_argument(
        "--modes",
        nargs="+",
        choices=[
            "control",
            "gated",
            "deadline",
            "trim",
            "safe",
            "tight",
            "recent0",
            "recent640",
            "recent720",
            "recent800",
            "recent900",
            "recent1000",
            "aware40",
            "aware60",
            "aware80",
            "aware100",
            "guard80",
            "bound80",
            "inset",
            "partial80",
            "slot",
            "slotBound",
        ],
        default=["control", "gated", "deadline", "safe", "tight"],
    )
    p.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "evidence/phase4/availability.csv",
    )
    p.add_argument("--stress", nargs="+", default=["normal", "combined120", "later2"])
    p.add_argument("--transit", nargs="+", type=int, default=[40])
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--skip", nargs="+", default=[])
    p.add_argument("--level", type=int, choices=(50, 95), default=95)
    opt = p.parse_args()
    rows = []
    loop = VirtualLoop()
    try:
        with patch.object(time, "monotonic", loop.time):
            for name, q, rates in profiles(opt.clock):
                if q != opt.level or name not in opt.jobs:
                    continue
                look = (
                    0
                    if name.endswith(("fixed0", "flow0", "burst0", "stall0"))
                    else 3
                    if name.endswith(("fixed3", "flow3", "once3"))
                    else 7
                )
                for case, trace in replay(opt.source):
                    if case in opt.skip:
                        continue
                    for stress in opt.stress:
                        for transit in opt.transit:
                            for mode in opt.modes:
                                for pos in range(0, 32, opt.stride):
                                    rows.append(
                                        dict(
                                            job=name,
                                            **measure(
                                                loop,
                                                rates,
                                                case,
                                                trace,
                                                pos,
                                                mode,
                                                transit,
                                                stress,
                                                look,
                                            ),
                                        )
                                    )
                        print(name, case, stress, len(rows), flush=True)
    finally:
        loop.close()
    write(opt.output, rows)


if __name__ == "__main__":
    main()
