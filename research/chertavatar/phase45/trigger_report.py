"""Apply the committed hold-time criterion. Never pool with original validation."""

import argparse
from pathlib import Path

import pandas as pd

from .outcomes import paired
from .selection import COLUMNS, rank
from .tables import save
from .trigger import ARMS, HOLDS


def eligible(q):
    if set(q.arm) != set(ARMS) or q.arm.duplicated().any():
        raise ValueError("Need each treatment exactly once")
    z = q.copy()
    b = z.set_index("arm").loc["weak"]
    z["eligible"] = (
        z.arm.isin(HOLDS)
        & (z.black == 0)
        & (z.dark == 0)
        & (z.jumps <= b.jumps)
        & (z.repeats == 0)
        & (z.altered_control < b.altered_control)
    )
    z["duration"] = z.arm.map(HOLDS)
    z = z.sort_values([*COLUMNS[:-1], "duration"])
    passed = z[z.eligible]
    return z, None if passed.empty else passed.iloc[0].arm


def compare(root, dest, late):
    d = pd.DataFrame(paired(root, ["start1", "start2"]))
    q, selected = eligible(rank(d, ARMS, ("weak", "plain")))
    print(q.round(4).to_string(index=False))
    print("Selected", selected)
    save(dest / "timer.csv", d)
    save(dest / "timer_rank.csv", q)
    if late:
        if selected is None:
            raise ValueError("No passing variant")
        e = pd.DataFrame(paired(root, late))
        if e.duplicated(["mode", "boundary", "arm"]).any():
            raise ValueError("Duplicated late trial")
        k = pd.MultiIndex.from_product([["whole", "fast"], [1110, 1144, 1188]])
        y = e.set_index(["mode", "boundary"])
        enabled = y[y.arm.eq(selected)].sort_index()
        weak = y[y.arm.eq("weak")].sort_index()
        if any(set(v.index) != set(k) for v in (enabled, weak)):
            raise ValueError("Missing late trial")
        ok = (
            (enabled.dark_ticks <= weak.dark_ticks).all()
            and (enabled.repeated_pairs <= weak.repeated_pairs).all()
            and enabled.jump_ticks.sum() <= weak.jump_ticks.sum()
        )
        save(dest / "timer_late.csv", e[e.arm.isin(["weak", "plain", selected])])
        print("Late screen passed", bool(ok))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--late", nargs=2)
    opt = ap.parse_args()
    compare(opt.root, opt.dest, opt.late)


if __name__ == "__main__":
    main()
