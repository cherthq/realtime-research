"""Predeclared local correction screen for unpublished frames. No subjective labels."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .checks import require
from .gamut_read import EARLY, LATE
from .tables import save


def totals(data, selected=None):
    parts = EARLY if selected is None else LATE
    candidates = ["local60", "local100"]
    require(selected is None or selected in candidates, "No eligible strength")
    arms = ["plain", "double", "offset100"] + (
        candidates if selected is None else [selected]
    )
    expected = {
        (arm, b, i) for arm in arms for b, end in parts.items() for i in range(b, end)
    }
    require(
        len(data) == len(expected)
        and set(zip(data.arm, data.boundary, data.i)) == expected
        and np.isfinite(data.drop(columns="arm")).all().all()
        and data.drop(columns="arm").ge(0).all().all()
        and data[["front", "back"]].gt(0).all().all()
        and data.exact.isin([0, 1]).all()
        and data.attempts.le(2).all()
        and data.accepted.le(data.attempts).all()
        and data[data.arm == "double"].attempts.eq(2).all()
        and data[data.arm == "plain"].attempts.eq(0).all()
        and data[data.arm.isin(["plain", "double"])].accepted.eq(0).all()
        and data.green.le(32 * 96 * 128).all()
        and data.excess.le(32 * 96 * 128).all()
        and data.cells.le(32 * 12 * 16).all()
        and data.cells.le(data.excess).all()
        and data.excess.le(data.cells * 64).all()
        and data.peak.le(data.green).all()
        and data.green.le(data.peak * 32).all(),
        "Inconsistent color trial",
    )
    ref = data[data.arm == "plain"].set_index("i")
    for (arm, start), x in data.sort_values("i").groupby(["arm", "boundary"]):
        exact = x[x.exact == 1]
        require(
            x[x.accepted.cumsum().eq(0)].exact.eq(1).all(), "Mismatch before first edit"
        )
        keys = ["green", "excess", "peak", "cells", "bright", "dark"]
        if len(exact):
            require(
                np.array_equal(exact[keys], ref.loc[exact.i, keys]),
                "Mismatch at identical RGB",
            )
        if arm == "double":
            require(
                np.array_equal(
                    x[["motion", "freeze", "jumps"]],
                    ref.loc[x.i, ["motion", "freeze", "jumps"]],
                ),
                "Nonrepeatable motion",
            )
        yield dict(
            arm=arm,
            boundary=start,
            n=len(x),
            matches=x.exact.sum(),
            tried=x.attempts.sum(),
            accepted=x.accepted.sum(),
            green=x.green.sum(),
            excess=x.excess.sum(),
            cells=x.cells.sum(),
            peak=x.peak.max(),
            dark=x.dark.sum(),
            bright=x.bright.sum(),
            jumps=x.jumps.sum(),
            freeze=x.freeze.sum(),
            late=x[["front", "back"]].gt(640).sum().sum(),
            front95=x.front.quantile(0.95),
            back95=x.back.quantile(0.95),
            movement=x.motion.sum() / (len(x) * 32 - 1),
        )


def decide(summary):
    """Send the smallest passing candidate to visual review before further testing."""
    controls = {31, 174}
    for arm in sorted(k for k in summary.arm.unique() if k.startswith("local")):
        for start, part in summary.groupby("boundary"):
            x = part.set_index("arm")
            original, offset, edit = (x.loc[s] for s in ("plain", "offset100", arm))
            require(original.movement > 0, "Static reference")
            m = edit.movement / original.movement
            checked = start not in controls
            healthy = edit.matches == edit.n
            if checked:
                require(original.green > 0 and original.cells > 0, "No measured event")
                gains = (
                    edit.green <= 0.5 * original.green
                    and edit.cells <= 0.75 * original.cells
                    and edit.green < offset.green
                    and edit.cells < offset.cells
                )
            else:
                gains = healthy
            safe = (
                edit.dark <= original.dark
                and edit.bright <= original.bright
                and edit.jumps <= original.jumps
                and not edit.freeze
                and not edit.late
                and 0.85 <= m <= 1.15
            )
            yield dict(
                arm=arm,
                boundary=start,
                event=checked,
                unchanged=healthy,
                movement_ratio=m,
                color=bool(gains),
                safe=bool(safe),
                passes=bool(safe and gains),
            )


def choose(rows):
    require(len(rows) > 0, "Empty gate")
    good = rows.groupby("arm").passes.all()
    return next((k for k in ("local60", "local100") if good.get(k, False)), None)


def analyze(data, selected=None):
    res = pd.DataFrame(totals(data, selected))
    gates = pd.DataFrame(decide(res))
    return res, gates, choose(gates)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--late", action="store_true")
    a = p.parse_args()
    selected = None
    for tag in ["early", "late"] if a.late else ["early"]:
        src = "paletteimages" if tag == "early" else "paletteend"
        data = pd.read_csv(a.root / src / "regions.csv")
        if tag == "late" and not selected:
            raise ValueError("Unapproved late run")
        res, gates, selected = analyze(data, selected)
        for suffix, table in [("blocks", data), ("windows", res), ("gates", gates)]:
            save(a.out / f"gamut_{tag}_{suffix}.csv", table)
        print(res[res.arm != "double"].round(3).to_string(index=False))
        print(gates.to_string(index=False))
        print("Pass to review", selected)


if __name__ == "__main__":
    main()
