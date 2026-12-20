"""Test the old one-time idle rebase with the four-evaluation packet budgets.

This is an optimistic virtual receiver. No decoder checkpoint is synthesized
here. Counts of assumed slots cannot be used as a measured improvement.
"""

import asyncio
import csv
import itertools
import json
import math
import time
from pathlib import Path
from unittest.mock import patch

from realtime.scripts.resume_replay import VirtualLoop
from research.chertavatar.phase2.simulate import simulate
from research.chertavatar.phase2.stream import ACTIVE_RESERVE, FS, RATE, REPLACE_RESERVE

from phase4.rebase import HOP, LIMITS, Cursor, Policy
from phase4.shadow import replay

from .intervals import write
from .subslot import need

CONDITIONS = ("normal", "combined120", "wire120", "later2", "later3", "later4")


def init(runner, rates, extra, audit):
    """Reserve both packets using only the current queue and measured costs."""
    if extra is None:
        return
    original = runner.worker.render
    policy = Policy(runner, LIMITS["shiftD"])
    default = policy.plan

    async def render(*args):
        edge = args[-1].parent
        if isinstance(edge, Cursor) and edge.fallback is not None and extra:
            await asyncio.sleep(extra)
        return await original(*args)

    def decide():
        plan = default()
        if not plan or not plan[1] or policy.started or audit:
            return plan
        edge = plan[0]
        now = time.monotonic()
        b = runner.worker.buffer
        timing = policy.progress
        slack = (edge.position - HOP - runner.published) / RATE - (now - timing.at)
        have = len(b.samples) / FS
        # The recorded mixed trace covers 23 ticks at each first request.
        reserve = need(have, 7, rates[0] + extra, rates[1], 0.080) if have >= 23 else 0
        audit.update(
            ticks=have,
            headroom=round(slack * 1000, 3),
            two_budget=round(reserve * 1000, 3),
            try_tick=edge.position // FS - 8,
        )
        if have < 23:
            reason = "late_audio"
        elif edge.position - HOP < runner.sent.position:
            reason = "committed"
        elif not any(p.end == edge and not p.item.speech_samples for p in runner.queue):
            reason = "no_idle_parent"
        elif not timing.stable(now):
            reason = "unstable_receipts"
        elif slack < reserve:
            reason = "insufficient_headroom"
        else:
            # Do not call _plan a second time or let the policy infer future delivery.
            with patch.object(policy, "plan", lambda: plan):
                candidate = policy.claim()
            if candidate[0] != edge:
                if candidate[0].position != edge.position - HOP or not isinstance(
                    candidate[0], Cursor
                ):
                    raise ValueError("Wrong early boundary")
                audit["reason"] = "assumed_checkpoint"
                return candidate
            reason = "idle_safety_reserve"
        audit["reason"] = reason
        return plan

    runner._plan = decide
    runner.worker.render = render


def run(loop, rates, phase, stress, trace, extra):
    audit, events = {}, []
    row = loop.run_until_complete(
        simulate(
            phase,
            "stream7",
            0,
            rates,
            ACTIVE_RESERVE,
            REPLACE_RESERVE,
            0.040,
            stress,
            tune=lambda r: init(r, rates, extra, audit),
            trace=trace,
            horizon=25,
            arrival_audit=events,
        )
    )
    backlog = [(x["needed"] - x["sent"]) * 1000 for x in events if x["part"] > 1]
    if not backlog or (extra is not None and not audit):
        raise ValueError("No continuing turn")
    return dict(
        first=row["wait_ms"],
        stall=row["stalls_ms"],
        late=row["late"],
        over_budget=sum(v > 160.01 for v in backlog),
        max_tail=round(max(backlog), 3),
        **audit,
    )


def study(src):
    with (src / "phase45/pcm.csv").open() as fp:
        (clock,) = [x for x in csv.DictReader(fp) if x["job"] == "mixctxplain"]
    if int(clock["equal_blocks"]) != 192 or int(clock["start"]) != 7:
        raise ValueError("Wrong timing baseline")
    rates = tuple(math.ceil(float(clock[k + "_p95"])) / 1000 for k in ("front", "back"))
    loop = VirtualLoop()
    try:
        with patch.object(time, "monotonic", loop.time):
            for (case, trace), stress, phase in itertools.product(
                replay(src / "phase4/availability.csv"), CONDITIONS, range(32)
            ):
                if case == "math" and stress in ("later3", "later4"):
                    continue
                ref = run(loop, rates, phase, stress, trace, None)
                for extra in (0.0, 0.080):
                    row = run(loop, rates, phase, stress, trace, extra)
                    yield dict(
                        case=case,
                        stress=stress,
                        phase=phase,
                        extra_ms=int(extra * 1000),
                        front_ms=round(rates[0] * 1000),
                        back_ms=round(rates[1] * 1000),
                        **{"base_" + k: v for k, v in ref.items()},
                        **row,
                        saved=round(ref["first"] - row["first"], 3),
                    )
    finally:
        loop.close()


def main():
    from inputs import ROOT

    rows = list(study(Path(__file__).resolve().parents[1] / "evidence"))
    if len(rows) != 1024:
        raise ValueError("Incomplete service grid")
    write(ROOT / "opportunities.csv", rows)
    (ROOT / "complete.json").write_text(json.dumps({"rows": len(rows)}))


if __name__ == "__main__":
    main()
