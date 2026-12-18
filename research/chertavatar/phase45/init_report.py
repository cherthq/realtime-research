"""Do the pre-render projections survive failure replays and negative controls?"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .initialization import INTERVENTIONS
from .outcomes import paired
from .rescue import read
from .selection import rank
from .tables import save


def select(df):
    q = rank(df, ["plain", "weak", *INTERVENTIONS], ("plain", "weak")).set_index("arm")
    motion = df.loc[df.boundary != 104].pivot(
        index=["mode", "boundary"], columns="arm", values="mae50"
    )
    ratio = motion.div(motion.plain, axis=0)
    if not np.isfinite(ratio).all().all() or (ratio <= 0).any().any():
        raise ValueError("Missing or invalid healthy motion")
    q["slowest"] = ratio.min()
    q["fastest"] = ratio.max()
    q["worst"] = np.abs(np.log(ratio)).max()
    q["eligible"] = False
    for arm in ("center50", "center100"):
        value = q.loc[arm]
        control = q.loc[arm.replace("center", "stripe")]
        q.loc[arm, "eligible"] = bool(
            value.dark == 0
            and value.dark < control.dark
            and value.repeats == 0
            and value.jumps <= q.loc["weak", "jumps"]
            and value.slowest >= 0.85
            and value.fastest <= 1.15
        )
    r = q[q.eligible].sort_values(["worst", "weight"])
    return q.reset_index(), None if r.empty else r.index[0]


def confirm(root, jobs, selected):
    if selected not in ("center50", "center100"):
        raise ValueError("Development gate failed")
    wanted = ["plain", "weak", selected, selected.replace("center", "stripe")]
    data = pd.DataFrame(paired(root, jobs))
    expected = pd.MultiIndex.from_product(
        [["fast", "whole"], [1110, 1144, 1188], wanted]
    )
    q = data.set_index(["mode", "boundary", "arm"])
    if set(q.index) != set(expected) or not q.index.is_unique:
        raise ValueError("Check late periods, treatments and controls")
    split_deadlines = []
    for name in jobs:
        cfg, rows = read(root / name)
        if cfg["mode"] == "fast":
            split_deadlines.extend(
                max(x["front"], x["back"]) for x in rows if x["arm"] == selected
            )
    if len(split_deadlines) != 44 or not np.isfinite(split_deadlines).all():
        raise ValueError("Unobserved deadline")
    summary = data.groupby("arm")[["dark_ticks", "jump_ticks", "repeated_pairs"]].sum()
    passed = bool(
        (summary.loc[selected] <= summary.loc["weak"]).all()
        and max(split_deadlines) <= 640
    )
    return data, passed, max(split_deadlines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--late", nargs=2)
    a = parser.parse_args()
    r = pd.DataFrame(paired(a.root, ["init1", "init2"]))
    save(a.out / "initial.csv", r)
    result, selected = select(r)
    save(a.out / "initial_rank.csv", result)
    print(result.round(4).to_string(index=False))
    print("Selected", selected)
    if a.late:
        data, passed, peak = confirm(a.root, a.late, selected)
        save(a.out / "initial_late.csv", data)
        print("Late check", passed, peak)


if __name__ == "__main__":
    main()
