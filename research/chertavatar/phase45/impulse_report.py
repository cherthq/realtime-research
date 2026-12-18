"""Apply the existing two-portrait gate before spending compute on transfer."""

import argparse
from pathlib import Path

import pandas as pd

from . import contrast
from .impulse import ARMS
from .tables import save


def select(rows):
    summaries = []
    if set(rows.arm) != {"p" + arm for arm in ARMS} or set(rows.portrait) != {
        "call02",
        "call07",
    }:
        raise ValueError("Incomplete development screen")
    for arm, g in rows.groupby("arm"):
        if len(g) != 2 or g.portrait.nunique() != 2:
            raise ValueError("Missing or duplicate portrait")
        least = g.interior8.min()
        net = min(g.net32.min(), g.net64.min())
        passed = bool(g.passed.eq(1).all() and least >= 1.02 and net >= 1)
        summaries.append(
            dict(
                arm=arm,
                valid=passed,
                control=arm.endswith(("away", "neg", "plain")),
                worst_interior=least,
                worst_net=net,
            )
        )
    table = pd.DataFrame(summaries)
    eligible = table[table.valid]
    other = eligible[eligible.control].worst_interior.max()
    ok = eligible[~eligible.control]
    if pd.notna(other):
        ok = ok[ok.worst_interior > other]
    best = sorted(
        ok.itertuples(),
        key=lambda r: (-r.worst_interior, abs(ARMS[r.arm[1:]][1]), r.arm),
    )
    table["selected"] = table.arm.eq(best[0].arm if best else "")
    return table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("proof", type=Path)
    a = p.parse_args()
    cases = {"reference": "timedev:plain", **{v: "pulse01:" + v for v in ARMS}}
    inputs = pd.DataFrame(contrast.states(a.root, cases))
    if (
        not inputs[["n"]].eq(48).all().all()
        or not inputs.loc[inputs.label.eq("plain"), ["state", "rgb"]].eq(48).all().all()
    ):
        raise ValueError("Unmatched control")
    save(a.proof / "impulse_setup.csv", inputs)
    controls = tuple("p" + v for v in ARMS if v.endswith(("neg", "away")))
    contrast.gate(
        a.root, a.proof, "impulse", "pulse", "pplain", "rhythmpulse", controls
    )
    t = select(pd.read_csv(a.proof / "impulse.csv"))
    save(a.proof / "impulse_rank.csv", t)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
