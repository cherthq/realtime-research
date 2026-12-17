"""Replay measured service budgets and recorded PCM releases on a virtual clock.

The first released sample is time zero. The virtual receiver checks exact
audio. Nothing here times a provider, codec, network, or physical endpoint.
"""

import argparse
import csv
import itertools
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from realtime.scripts.resume_replay import VirtualLoop
from research.chertavatar.phase2.simulate import simulate
from research.chertavatar.phase2.stream import ACTIVE_RESERVE, REPLACE_RESERVE

from phase4.onset import Admission, Costs
from phase4.shadow import replay


def profiles(path):
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    names = sorted({r["job"] for r in rows})
    for name in names:
        data = [r for r in rows if r["job"] == name]
        if not all(
            r["arm"] == "fast" and int(r["initial"]) and int(r["noise"]) for r in data
        ):
            raise ValueError("Supply clocks from synchronized fast arms")
        m = np.array([[float(r[k]) for k in ["front", "back"]] for r in data])
        if not np.isfinite(m).all() or (m <= 0).any():
            raise ValueError("Invalid service times")
        for level in (50, 95):
            # Pair marginal percentiles as fixed service budgets. Do not
            # interpret this as the distribution of end-to-end observations.
            yield name, level, tuple(np.ceil(np.percentile(m, level, axis=0)) / 1000)


def simulate_one(loop, name, level, rates, case, trace, phase, mode, transit, stress):
    selected = []

    timer = mode.startswith("timer")

    def tune(runner):
        if timer:
            from .sender import attach

            attach(runner, int(mode[5:]) / 1000, 0.16)
            return
        policy = Admission(
            runner,
            Costs(
                front=rates[0] + 0.030,
                back=rates[1] + 0.030,
                claim=0.27,
                following=0.275,
                runway=1.48,
                shadow=0.04,
                final_check=True,
            ),
        )
        runner._plan = policy.plan
        selected.append(policy)

    row = loop.run_until_complete(
        simulate(
            phase,
            "stream7" if timer or mode == "guarded" else mode,
            0 if trace else 80,
            rates,
            ACTIVE_RESERVE,
            REPLACE_RESERVE,
            transit / 1000,
            stress,
            tune=tune if timer or mode == "guarded" else None,
            trace=trace,
            horizon=25,
        )
    )
    return dict(
        job=name,
        budget=level,
        case=case,
        policy=mode,
        pad=sum(x[1] for p in selected for x in p.chosen),
        **row,
    )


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
    p.add_argument(
        "--modes",
        nargs="+",
        choices=[
            "queue7",
            "stream7",
            "guarded",
            "stream3",
            "stream0",
            "timer120",
            "timer160",
        ],
        default=["queue7", "stream7", "guarded"],
    )
    p.add_argument("--transit", type=int, nargs="+", default=[0, 40, 100])
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--challenge", nargs="+", default=["normal", "combined120"])
    p.add_argument("--synthetic", action="store_true")
    a = p.parse_args()
    loop = VirtualLoop()
    w = None
    count = 0
    try:
        with (
            patch.object(time, "monotonic", loop.time),
            a.output.open("x", newline="") as fp,
        ):
            sources = [("paced", None)] if a.synthetic else list(replay(a.source))
            for (name, level, rates), (
                case,
                trace,
            ), mode, stress, transit, i in itertools.product(
                profiles(a.clock),
                sources,
                a.modes,
                a.challenge,
                a.transit,
                range(0, 32, a.stride),
            ):
                row = simulate_one(
                    loop, name, level, rates, case, trace, i, mode, transit, stress
                )
                if w is None:
                    w = csv.DictWriter(fp, list(row))
                    w.writeheader()
                w.writerow(row)
                count += 1
    finally:
        loop.close()
    print("checked waveforms", count)


if __name__ == "__main__":
    main()
