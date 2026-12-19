"""Exploratory changes in sustained aperture and motion between two render sizes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import intervals, tables
from .checks import require
from .design import TRANSFER
from .detail import NORM


def validate(rows, faces):
    keys = ["key", "arm", "mirror"]
    want = pd.MultiIndex.from_product([TRANSFER, NORM, [0, 1]], names=keys)
    require(
        rows.set_index(keys).index.sort_values().equals(want.sort_values()),
        "Missing orientation, arm or portrait",
    )
    require(np.isfinite(rows.drop(columns=keys)).all().all(), "Incomplete motion")
    for v, side in enumerate(("normal", "mirror")):
        g = rows[rows.mirror == v].set_index(keys[:2])
        t = faces.set_index(keys[:2]).loc[g.index]
        require(
            t["idle_open_ms_" + side].eq(g.pause_ms8).all(),
            "Primary metric failed to match",
        )
    for scene in ["voice", "pause"]:
        n = rows[scene + "_ticks"]
        require(n.nunique() == 1 and n.min() > 4, "Unequal scored duration")
        limits = rows[[f"{scene}_ms{i}" for i in (4, 8, 12, 16)]].to_numpy()
        require(
            (np.diff(limits, axis=1) <= 0).all()
            and (limits >= 0).all()
            and (limits <= n.max() * 40).all()
            and (limits % 40 == 0).all(),
            "Inconsistent aperture thresholds",
        )
        last = n
        for lag in [1, 2, 4]:
            x = rows[f"{scene}_pairs{lag}"]
            require(
                x.nunique() == 1 and x.min() > 0 and x.lt(last).all(),
                "Wrong pair count",
            )
            last = x


def compare(rows, faces):
    validate(rows, faces)
    for mirror, y in rows.groupby("mirror"):
        names = [
            c
            for c in y
            if c not in ("key", "mirror", "arm")
            and "pairs" not in c
            and "ticks" not in c
        ]
        for control in ("small", "trim"):
            a, b = [
                y[y.arm == arm].set_index("key").loc[list(TRANSFER), names]
                for arm in (control, "large")
            ]
            d = b - a
            estimate, low, high = intervals.bootstrap(d)
            for j, k in enumerate(names):
                yield dict(
                    control=control,
                    test="large",
                    mirror=mirror,
                    metric=k,
                    a=a[k].median(),
                    b=b[k].median(),
                    estimate=estimate[j],
                    low=low[j],
                    high=high[j],
                    up=(d[k] > 0).sum(),
                    down=(d[k] < 0).sum(),
                    ties=(d[k] == 0).sum(),
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("job", default="pausegrid", nargs="?")
    a = parser.parse_args()
    rows = pd.read_csv(a.root / a.job / "gaps.csv")
    faces = pd.read_csv(a.out / "detail_cases.csv")
    out = pd.DataFrame(compare(rows, faces))
    # Keep all input digits to preserve tiny paired changes in rechecking.
    rows.to_csv(a.out / "pause_raw.csv", index=False, lineterminator="\n")
    tables.save(a.out / "pause_metrics.csv", out)
    print(
        out[
            (out.control == "trim")
            & out.metric.isin(
                [
                    "pause_ms4",
                    "pause_ms8",
                    "pause_ms12",
                    "pause_ms16",
                    "pause_mean4",
                    "voice_mean4",
                    "pause_p95_4",
                ]
            )
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
