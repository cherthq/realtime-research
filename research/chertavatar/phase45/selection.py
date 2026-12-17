"""Select a development intervention without observing later correction outcomes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .exposure import RULES
from .outcomes import paired

COLUMNS = [
    "black",
    "dark",
    "jumps",
    "repeats",
    "altered_control",
    "movement_change",
    "weight",
    "arm",
]


def rank(y, arms=RULES, controls=("plain", "wrong", "fixed")):
    indices = ["mode", "boundary"]
    panel = y.set_index([*indices, "arm"])
    expected = pd.MultiIndex.from_product(
        [["fast", "whole"], [4, 56, 104], sorted(arms)]
    )
    if set(panel.index) != set(expected) or panel.index.has_duplicates:
        raise ValueError("Select on both development sets exactly once")
    if not (y.blocks == y.boundary.map({4: 6, 56: 11, 104: 12})).all():
        raise ValueError("Changed development periods")
    base = y.loc[y.arm.eq("plain") & y.boundary.ne(104)].set_index(indices)
    if not (base.mae50 > 0).all() or not y.loc[y.arm.eq("plain"), "dark_ticks"].sum():
        raise ValueError("Negative and positive controls required")
    out = []
    for name, a in y.groupby("arm"):
        c = a.loc[a.boundary != 104].set_index(indices)
        out.append(
            {
                "arm": name,
                "eligible": name not in controls,
                "black": a.black_ticks.sum(),
                "dark": a.dark_ticks.sum(),
                "jumps": a.jump_ticks.sum(),
                "repeats": a.repeated_pairs.sum(),
                "altered_control": (c.blocks - c.matched).sum(),
                "movement_change": np.median(np.abs(c.mae50 / base.mae50 - 1)),
                "weight": a.weight.sum(),
            }
        )
    z = pd.DataFrame(out).sort_values(COLUMNS).reset_index(drop=True)
    if not np.isfinite(z[["movement_change", "weight"]].to_numpy()).all():
        raise ValueError("Missing scores")
    return z


def choose(p):
    row = p.loc[p.eligible].iloc[0]
    if row.black or row.dark:
        return None
    return row.arm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("experiments", nargs=2)
    opt = parser.parse_args()
    result = rank(pd.DataFrame(paired(opt.out, opt.experiments)))
    print(result.to_string(index=False))
    print("Selected", choose(result))


if __name__ == "__main__":
    main()
