"""Reduce the predeclared mixed four-recording study.

Portrait-resampled effects measure sensitivity to the eight portraits in
this study. The 32 starts per arm are crossed, not independent speakers.
"""

import json

import numpy as np
import pandas as pd

from . import intervals
from .design import TRANSFER
from .sequence import SOURCES
from .tables import dist


def load(root, name, people=TRANSFER):
    folder = root / name
    t = pd.read_csv(folder / "edges.csv")
    spec = json.loads((folder / "complete.json").read_text())
    if spec["rows"] != len(t) or spec["tracks"] * 12 != len(t):
        raise ValueError("Missing reference windows")
    offsets = np.cumsum(SOURCES) + np.arange(4) * 160
    if not t.recording.isin([1, 2, 3, 4]).all() or not pd.api.types.is_integer_dtype(
        t.recording
    ):
        raise ValueError("Invalid recording")
    if not np.array_equal(t.offset.to_numpy(), offsets[t.recording.to_numpy() - 1]):
        raise ValueError("Wrong alignment")
    if t.duplicated(["arm", "key", "recording", "mirror", "threshold"]).any():
        raise ValueError("Duplicated reference window")
    if not (
        t.groupby(["arm", "mirror", "key", "threshold"]).recording.nunique() == 4
    ).all():
        raise ValueError("Missing recording")
    expected = pd.MultiIndex.from_product(
        [sorted(t.arm.unique()), [0, 1], [0.065, 0.08, 0.095], people],
        names=["arm", "mirror", "threshold", "key"],
    )
    if set(t.groupby(list(expected.names)).groups) != set(expected):
        raise ValueError("Incomplete mixed panel")
    for k in ("first", "last", "active"):
        if not ((t[k + "_miss"] >= 0) & (t[k + "_n"] >= t[k + "_miss"])).all():
            raise ValueError("Invalid mouth counts")
    if not (
        (t.quiet_usable_ms >= t.quiet_open_ms) & (t.quiet_open_ms >= t.sustained_ms)
    ).all():
        raise ValueError("Invalid quiet spans")
    return t


def rates(d):
    """Counts have their own denominators. A missing opening is never zero lag."""
    group = {
        "scenes": len(d),
        "unknown_ms": d.unknown_ms.sum(),
        "at_risk": d.at_risk.sum(),
        "rest_ms": d.quiet_usable_ms.sum(),
        "open_ms": d.quiet_open_ms.sum(),
        "sustained_ms": d.sustained_ms.sum(),
        "source_starts": int(d.src_tick.notna().sum()),
        "restart_n": int(d.restart_ms.notna().sum()),
        "restart_early": int((d.restart_ms < -80).sum()),
        "restart_late": int((d.restart_ms > 80).sum()),
        "mean_corr": d["corr"].mean(),
        "lag_n": int(d.best_ms.notna().sum()),
    }
    for k in ("restart_ms", "best_ms"):
        z = d[k].dropna()
        group[k] = z.median() if len(z) else None
        group["abs_" + k] = z.abs().mean() if len(z) else None
    for k in ("first", "last", "active"):
        n = int(d[k + "_n"].sum())
        misses = int(d[k + "_miss"].sum())
        group[k + "_n"] = n
        group[k + "_miss"] = misses
        group[k + "_frac"] = misses / n if n else None
        group[k + "_gap_mae"] = d[k + "_error"].mean()
    return group


def speech(df, people=TRANSFER):
    for (name, mirror, t), v in df.groupby(["arm", "mirror", "threshold"]):
        if len(v) != 4 * len(people):
            raise ValueError("Invalid group")
        yield {"arm": name, "mirror": mirror, "threshold": t, **rates(v)}


def by_recording(df):
    short = df[(df.mirror == 0) & (df.threshold == 0.08)]
    for (name, i), v in short.groupby(["arm", "recording"]):
        yield {"arm": name, "recording": i, "offset": v.offset.iloc[0], **rates(v)}


def paired(df, comparisons):
    data = {
        k: rates(v)
        for k, v in df[df.threshold == 0.08].groupby(["arm", "mirror", "key"])
    }
    for panel, _, control, right, people in comparisons:
        for rival in right.split():
            for mirror in [0, 1]:
                cols = (
                    "first_frac",
                    "last_frac",
                    "active_frac",
                    "active_gap_mae",
                    "mean_corr",
                    "open_ms",
                    "sustained_ms",
                    "restart_n",
                    "restart_early",
                )
                a, b = [
                    np.array(
                        [[data[(arm, mirror, k)][m] for m in cols] for k in people],
                        dtype=float,
                    )
                    for arm in (control, rival)
                ]
                vals, lo, hi = intervals.bootstrap(b - a)
                for j, name in enumerate(cols):
                    yield {
                        "panel": panel,
                        "control": control,
                        "trial": rival,
                        "mirror": mirror,
                        "metric": name,
                        "n": len(people),
                        "a": np.median(a[:, j]),
                        "b": np.median(b[:, j]),
                        "paired": vals[j],
                        "low": lo[j],
                        "high": hi[j],
                        "lower": int(sum(b[:, j] < a[:, j])),
                        "higher": int(sum(b[:, j] > a[:, j])),
                    }


def context(directory, anchor):
    from .check_context import audit

    df = pd.DataFrame(audit(directory, anchor))
    for job, arm in df.groupby("job"):
        if not (arm["left"] == arm["right"]).all():
            raise ValueError("Expected mirrored right context")
        result = {
            "job": job,
            "n": len(arm),
            "equal_blocks": int(arm.rgb.sum()),
            "start": int(arm.left.min()),
        }
        for w in ("front", "back"):
            result.update({w + "_" + k: v for k, v in dist(arm[w]).items()})
            result[w + "_late"] = int(sum(arm[w] > 640))
            result[w + "_updates"] = arm[w + "_refresh"].mean()
            result[w + "_seen"] = arm[w + "_final"].mean()
        yield result


def paired_quality(d, first):
    for (job, metric), t in d[d.key.isin(TRANSFER)].groupby(["job", "metric"]):
        m = t.pivot(index="key", columns="arm", values="mean")
        if set(m.index) != set(TRANSFER) or m.isna().any().any():
            raise ValueError("Missing image pairs")
        x = m[first]
        for other in m:
            if other == first:
                continue
            y = m[other]
            d0, lo, hi = intervals.bootstrap((y - x).to_numpy()[:, None])
            yield {
                "job": job,
                "metric": metric,
                "a": first,
                "b": other,
                "portraits": len(x),
                "median_a": np.median(x),
                "median_b": np.median(y),
                "paired": d0[0],
                "low": lo[0],
                "high": hi[0],
                "higher": int((y > x).sum()),
            }
