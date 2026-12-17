"""Test whether a movement result is specific to a fixed box or a small time scale."""

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort, finished

from .natural import PORTRAITS
from .shoulder_path import ARMS, GAMMA, GRID, PEOPLE, intervals

JOB = "shoulderpath"
ALL = 2


def roster():
    d = pd.DataFrame(
        [(a, b, lag) for _, a, b, lag in intervals()], columns=["start", "end", "lag"]
    )
    d["crossing"] = (d.start // 16 != d.end // 16).astype(int)
    return d


def pool(tracks):
    expected = roster()
    part = []
    for row in tracks:
        x = pd.DataFrame(
            row["samples"], columns=["start", "end", "lag", "support", "speed"]
        )
        if not (
            x[["start", "end", "lag"]].equals(expected[["start", "end", "lag"]])
            and x.support.ge(0).all()
            and x.support.ge(6).eq(x.speed.notna()).all()
            and np.isfinite(x.speed.dropna()).all()
            and x.speed.dropna().ge(0).all()
        ):
            raise ValueError("Incorrect endpoints or support")
        part.append(x.speed.rename((row["key"], row["method"])))
    d = pd.concat(part, axis=1)
    if d.columns.has_duplicates or set(d.columns) != {
        (k, m) for k in PEOPLE for m in ARMS
    }:
        raise ValueError("Missing shoulder comparison")
    result = []
    expected["i"] = expected.index
    both = pd.concat([expected, expected.assign(crossing=ALL)])
    for (lag, crossing), segment in both.groupby(["lag", "crossing"]):
        for key in PEOPLE:
            all_readings = d[key].iloc[segment.i]
            common = all_readings.dropna()
            for arm in ARMS:
                result.append(
                    {
                        "lag": lag,
                        "crossing": crossing,
                        "key": key,
                        "method": arm,
                        "n": len(all_readings),
                        "available": all_readings[arm].count(),
                        "matched": len(common),
                        "p50": common[arm].median(),
                        "p95": common[arm].quantile(0.95),
                    }
                )
    return pd.DataFrame(result)


def export(root):
    cfg = finished(root, JOB)
    if not (cfg["gamma"] == GAMMA and cfg["grid"] == GRID and cfg["rows"] == 40):
        raise ValueError("Different measurement")
    return {
        "shoulder_shift": pd.DataFrame({"i": range(4), "value": cfg["synthetic"]}),
        "shoulder_path": pool(rows(root / JOB, "movement.jsonl")),
    }


def check(load):
    d, sanity = load("shoulder_path"), load("shoulder_shift")
    if not (
        list(sanity.i) == list(range(4))
        and np.all(
            np.abs(sanity.value.to_numpy() - [2, 1, 0.625, 0])
            <= [0.05, 0.025, 0.02, 1e-4]
        )
    ):
        raise ValueError("Shoulder calibration failed")
    cohort(d, lag=[1, 8], crossing=[0, 1, ALL], key=PEOPLE, method=ARMS)
    r = roster()
    counts = pd.concat([r, r.assign(crossing=ALL)]).groupby(["lag", "crossing"]).size()
    totals = d.pivot(
        index=["key", "method", "lag"],
        columns="crossing",
        values=["n", "matched", "available"],
    )
    totals.columns = totals.columns.swaplevel()
    if not (
        np.isfinite(d.drop(columns=["key", "method"])).all().all()
        and d.set_index(["lag", "crossing"])
        .n.eq(counts.reindex(pd.MultiIndex.from_frame(d[["lag", "crossing"]])))
        .all()
        and (totals[0] + totals[1]).equals(totals[2])
        and d.matched.between(1, d.available).all()
        and d.available.le(d.n).all()
        and d.p50.gt(0).all()
        and d.p50.le(d.p95).all()
        and d.groupby(["key", "lag", "crossing"]).matched.nunique().eq(1).all()
    ):
        raise ValueError("Changed shoulder endpoint roster")
    summary = []
    for name, group in (("all", d), ("transfer", d[~d.key.isin(PORTRAITS)])):
        for (lag, location), sample in group.groupby(["lag", "crossing"]):
            x = sample.pivot(index="key", columns="method", values="p50")
            ratio = x.div(x.adaptive4, axis=0)
            z = sample[sample.method == "adaptive4"]
            eligible = z.matched.sum() / z.n.sum()
            if len(x) != (10 if name == "all" else 8):
                raise ValueError("Expected distinct portrait counts")
            for arm in ARMS:
                r = ratio[arm]
                summary.append(
                    {
                        "panel": name,
                        "lag": lag,
                        "crossing": location,
                        "method": arm,
                        "ratio": r.median(),
                        "min": r.min(),
                        "max": r.max(),
                        "better": int(r.gt(1).sum()),
                        "coverage": eligible,
                        "within": eligible >= 0.95 and 0.9 <= r.median() <= 1.15,
                    }
                )
    return pd.DataFrame(summary)
