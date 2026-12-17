"""Match each opening against the same source, release schedule and phase."""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from .tables import save

MODES = ("control", "bound80", "inset", "partial80")


SLOTS = ("control", "bound80", "slot", "slotBound")


def analyze(d, modes=MODES):
    if not (
        d.look.eq(7).all()
        and d.transit.eq(40).all()
        and d.job.nunique() == 1
        and set(d["mode"]) == set(modes)
    ):
        raise ValueError("Different source or arrival assumptions")
    cases = ("answer", "search", "math")
    stress = ("normal", "later2", "combined120", "wire120", "later3", "later4")
    key = ["stress", "case", "phase"]
    combos = {
        (s, t, i)
        for s in stress
        for t in cases
        for i in range(32)
        if t != "math" or s not in ("later3", "later4")
    }
    ref = d.set_index(["mode", *key]).sort_index()
    if not ref.index.is_unique:
        raise ValueError("Duplicate start slot")
    for name in modes:
        trial = ref.loc[name]
        if combos != set(trial.index):
            raise ValueError("Partial sweep")
        base = ref.loc["control"].loc[trial.index]
        for group in ("all", *stress):
            choose = np.asarray(
                [
                    group == "all" or x == group
                    for x in trial.index.get_level_values("stress")
                ]
            )
            a, b = base[choose], trial[choose]
            saved = a["first"] - b["first"]
            yield dict(
                mode=name,
                stress=group,
                n=len(a),
                control=a["first"].median(),
                candidate=b["first"].median(),
                p95=b["first"].quantile(0.95),
                paired=saved.median(),
                wins=int((saved > 0.01).sum()),
                losses=int((saved < -0.01).sum()),
                max_gain=saved.max(),
                max_cost=max(0, -saved.min()),
                mean_gain=saved.mean(),
                gaps=int((b.stall > 0.01).sum()),
                worse_gap=int((b.stall - a.stall > 0.01).sum()),
                extra_queued=int((b.over_budget > a.over_budget).sum()),
                missed=int(b.late.sum()),
                tail=b.max_tail.max(),
                peak=b.peak.max(),
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("jobs", nargs="+")
    p.add_argument("--slots", action="store_true")
    args = p.parse_args()
    table = pd.concat([pd.read_csv(args.root / (k + ".csv")) for k in args.jobs])
    results = list(analyze(table, SLOTS if args.slots else MODES))
    save(args.out / ("lead_slots.csv" if args.slots else "lead.csv"), results)
    print(
        pd.DataFrame(results)
        .query("stress in ['all','normal']")
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
