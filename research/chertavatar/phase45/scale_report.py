"""Check contraction gating on the same windows used for the earlier detector."""

import argparse
from pathlib import Path

import pandas as pd

from .contraction import ARMS, CANDIDATES
from .outcomes import paired
from .selection import rank
from .tables import save


def choose(panel):
    scores = rank(panel, ARMS, controls=("plain", "weak", "complement"))
    base = scores.set_index("arm").loc["weak"]
    scores["clean"] = (
        scores.black.eq(0)
        & scores.dark.eq(0)
        & scores.jumps.le(base.jumps)
        & scores.repeats.eq(0)
        & scores.altered_control.lt(base.altered_control)
    )
    scores["eligible"] = scores.clean & scores.arm.isin(CANDIDATES)
    keys = ["altered_control", "movement_change", "weight", "arm"]
    passing = scores[scores.eligible].sort_values(keys)
    return scores, None if passing.empty else passing.iloc[0].arm


def passed(panel, name):
    if name not in CANDIDATES:
        raise ValueError("Select on early replays first")
    keys = ["mode", "boundary", "arm"]
    expected = pd.MultiIndex.from_product(
        [["whole", "fast"], [1110, 1144, 1188], ["plain", "weak", name]]
    )
    q = panel.set_index(keys)
    if (
        q.index.has_duplicates
        or set(q.index) != set(expected)
        or not (
            panel.blocks == panel.boundary.map({1110: 15, 1144: 12, 1188: 17})
        ).all()
    ):
        raise ValueError("Wrong set of late trials")
    test = q.xs(name, level="arm").sort_index()
    weak = q.xs("weak", level="arm").sort_index()
    return bool(
        (test.dark_ticks <= weak.dark_ticks).all()
        and (test.black_ticks <= weak.black_ticks).all()
        and (test.repeated_pairs <= weak.repeated_pairs).all()
        and test.jump_ticks.sum() <= weak.jump_ticks.sum()
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("early", nargs=2)
    p.add_argument("--late", nargs=2)
    a = p.parse_args()
    early = pd.DataFrame(paired(a.root, a.early))
    scores, name = choose(early)
    save(a.dest / "contraction.csv", early)
    save(a.dest / "contraction_rank.csv", scores)
    print(scores.round(4).to_string(index=False))
    print("Selected", name)
    if a.late:
        data = pd.DataFrame(paired(a.root, a.late))
        ok = passed(data, name)
        save(a.dest / "contraction_late.csv", data)
        print(
            data.groupby("arm")[
                ["dark_ticks", "repeated_pairs", "jump_ticks", "acted"]
            ].sum()
        )
        print("Passed", ok)


if __name__ == "__main__":
    main()
