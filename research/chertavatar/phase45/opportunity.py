"""How often can a 32-tick render start without waiting for new speech?

Read the original runner's admission decisions before changing any of them.
The PCM arrival order and front/back compute budgets come from actual runs.
A counterfactual opportunity is an upper bound, not a scheduling improvement.
"""

import argparse
import time
from pathlib import Path
from unittest.mock import patch

from realtime.scripts.resume_replay import VirtualLoop
from research.chertavatar.phase2.simulate import simulate
from research.chertavatar.phase2.stream import (
    ACTIVE_RESERVE,
    FIRST,
    FS,
    REPLACE_RESERVE,
)

from phase4.shadow import replay

from .intervals import write
from .turns import profiles


def allow(tick, consumed, available, receiving):
    if tick < FIRST or (tick - FIRST) % 16 or consumed < 0 or available <= 0:
        raise ValueError("Unexpected speaking request")
    # Only noninitial continuations with known samples past the middle.
    return bool(
        consumed
        and (tick - FIRST) % 32 == 0
        and available > 16 * FS
        and (not receiving or available >= 39 * FS)
    )


def instrument(runner, log):
    old = runner._request

    def record(parent, audio, speech):
        buf = runner.worker.buffer
        if speech and parent.position:
            tick = parent.position // FS
            log.append(
                {
                    "tick": tick,
                    "front": int((tick - FIRST) % 32 == 0),
                    "read": buf.position,
                    "available": len(buf.samples) / FS,
                    "receiving": int(buf.receiving),
                    "lead": (parent.position - runner.published) / 48,
                    "eligible": int(
                        allow(tick, buf.position, len(buf.samples), buf.receiving)
                    ),
                }
            )
        return old(parent, audio, speech)

    runner._request = record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clock", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "evidence/phase4/availability.csv",
    )
    a = p.parse_args()
    rows = []
    loop = VirtualLoop()
    try:
        with patch.object(time, "monotonic", loop.time):
            for name, q, rates in profiles(a.clock):
                if q != 95:
                    continue
                for case, trace in replay(a.source):
                    for stamp in range(32):
                        entries = []
                        r = loop.run_until_complete(
                            simulate(
                                stamp,
                                "stream7",
                                0,
                                rates,
                                ACTIVE_RESERVE,
                                REPLACE_RESERVE,
                                0.04,
                                "normal",
                                trace=trace,
                                horizon=25,
                                tune=lambda runner, batch=entries: instrument(
                                    runner, batch
                                ),
                            )
                        )
                        for row in entries:
                            rows.append(
                                dict(
                                    job=name,
                                    case=case,
                                    phase=stamp,
                                    wait_ms=r["wait_ms"],
                                    **row,
                                )
                            )
    finally:
        loop.close()
    write(a.output, rows)
    print(len(rows), "requests,", sum(z["eligible"] for z in rows), "eligible pairs")


if __name__ == "__main__":
    main()
