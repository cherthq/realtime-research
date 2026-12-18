"""Observe earlier speech packets at a fixed dispatch time in the virtual runner."""

import argparse
import itertools
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from realtime.scripts.resume_replay import VirtualLoop
from research.chertavatar.phase2.stream import FIRST, FS, STEP

from phase4.shadow import replay

from .tables import save
from .turns import simulate_one


def observe(runner, rows):
    request = runner._request

    def watched(parent, audio, speech):
        if speech:
            buffer = runner.worker.buffer
            start, tick = divmod(parent.position, FS)
            off, sub = divmod(buffer.position, FS)
            available, fraction = divmod(len(buffer.samples), FS)
            if tick or sub or fraction or (start - FIRST) % STEP or speech % FS:
                raise ValueError("Off-grid release")
            if buffer.receiving and available < 23:
                raise ValueError("Started before eligibility")
            rows.append(
                {
                    "block": start,
                    "front": int((start - FIRST) % (2 * STEP) == 0),
                    "offset": off,
                    "ticks": speech // FS,
                    "open": int(buffer.receiving),
                    "available": available,
                    "extra": min(STEP, max(0, available - 23)),
                }
            )
        return request(parent, audio, speech)

    runner._request = watched


def study(paths, timing):
    from . import turns

    times = timing[timing.job == "mixsplit"]
    if len(times) != 192 or not times[["rgb", "state"]].eq(1).all().all():
        raise ValueError("Unvalidated clocks")
    loop = VirtualLoop()
    try:
        with patch.object(time, "monotonic", loop.time):
            for (case, trace), level, phase, test in itertools.product(
                replay(paths), (50, 95), range(32), ("normal", "combined120")
            ):
                rates = tuple(
                    np.ceil(times[["b_front", "b_back"]].quantile(level / 100)) / 1000
                )
                args = (
                    loop,
                    "mixsplit",
                    level,
                    rates,
                    case,
                    trace,
                    phase,
                    "stream7",
                    40,
                    test,
                )
                original = simulate_one(*args)
                rows = []

                async def instrument(*args, **kwargs):
                    if kwargs["tune"] is not None:
                        raise ValueError("Unmodified runner required")
                    kwargs["tune"] = lambda r: observe(r, rows)
                    return await simulate(*args, **kwargs)

                simulate = turns.simulate
                with patch.object(turns, "simulate", instrument):
                    twin = simulate_one(*args)
                if original != twin:
                    raise ValueError("Observation changed the clock")
                # A branch can finish after a pending packet becomes irreversible.
                # In a single non-cancelled turn, a rejected proposal consumes
                # nothing. The next attempt then starts at the very same offset.
                pos = 0
                discarded = 0
                for index, obs in enumerate(rows):
                    if pos != obs["offset"]:
                        raise ValueError("Missing audio offset")
                    if index + 1 < len(rows) and rows[index + 1]["offset"] == pos:
                        discarded += 1
                        continue
                    pos += obs["ticks"]
                    yield {
                        "case": case,
                        "level": level,
                        "start": phase,
                        "test": test,
                        "stalled": int(twin["stalls_ms"] > 0),
                        "discarded_before": discarded,
                        **obs,
                    }
                if discarded > twin["late"] or pos * FS != trace.size:
                    raise ValueError("Short buffer")
    finally:
        loop.close()


def summary(data):
    if data.groupby(["level", "start", "test", "case"]).ngroups != 384:
        raise ValueError("Not all traces ran")
    chosen = data[data.front == 1]
    for (level, test, receiving), d in chosen.groupby(["level", "test", "open"]):
        yield dict(
            level=level,
            test=test,
            receiving=receiving,
            earlier=len(d),
            turns=d.groupby(["case", "start"]).ngroups,
            any=int(d.extra.gt(0).sum()),
            full=int(d.extra.eq(16).sum()),
            no_stall_with_extra=int((d.extra.gt(0) & d.stalled.eq(0)).sum()),
            median=d.extra.median(),
            p95=d.extra.quantile(0.95),
            maximum=d.extra.max(),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    a = p.parse_args()
    src = (
        Path(__file__).resolve().parents[1] / "evidence" / "phase4" / "availability.csv"
    )
    rows = pd.DataFrame(study(src, pd.read_csv(a.output / "timings.csv")))
    s = pd.DataFrame(summary(rows))
    save(a.output / "available.csv", s)
    save(a.output / "buffer.csv", rows)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
