"""Independent pixel observations on the sampled listening trace."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3 import quiet_metrics as qm

from .feedback import ARMS
from .natural import PORTRAITS


def collect(root, job):
    folder = root / job
    spec = json.loads((folder / "complete.json").read_text())
    arms = ARMS if job == "pulseview" else ARMS[:2]
    if (
        spec["release"]
        or spec["stride"] != 4
        or spec["study"] != ("pulseidle" if job == "pulseview" else "aimrest")
    ):
        raise ValueError("Unexpected job or sample cadence")
    a = pd.DataFrame(rows(folder, "points.jsonl", "rows"))
    qm.grid(a, key=PORTRAITS, method=arms, sample=range(384))
    if not (
        a[["gap", "lip", "skin"]].ge(0).all().all()
        and np.isfinite(a[["gap", "lip", "skin"]]).all().all()
    ):
        raise ValueError("Missing observation")
    a = a.sort_values(["key", "method", "sample"])
    a["opened"] = a.gap.gt(0.08)
    a["d"] = a.groupby(["key", "method"]).gap.diff().abs()
    a["panel"] = np.asarray(qm.INTERVALS)[
        np.searchsorted([32, 144, 352], a["sample"], side="right")
    ]
    a.loc[a["sample"].eq(0), ["lip", "skin"]] = np.nan
    g = a.groupby(["key", "method", "panel"])
    return g.agg(
        n=("sample", "size"),
        counts=("opened", "sum"),
        gap=("gap", "median"),
        d=("d", "mean"),
        lip=("lip", "mean"),
        skin=("skin", "mean"),
        exc=("gap", lambda s: s.quantile(0.95) - s.quantile(0.05)),
    ).reset_index()


def export(root):
    x = collect(root, "pulseview")
    y = collect(root, "aimview")
    columns = ["key", "method", "panel"]
    z = x[x.method.isin(ARMS[:2])].set_index(columns).sort_index()
    if not z.equals(y.set_index(columns).sort_index()):
        raise ValueError("Independent repeated measurements diverged")
    return {"pulse_mirror": x}


def verify(x):
    qm.grid(x, key=PORTRAITS, method=ARMS, panel=qm.INTERVALS)
    values = x.drop(columns=["key", "method", "panel"])
    if not (
        x.n.eq(x.panel.map(qm.SIZE)).all()
        and x.counts.le(x.n).all()
        and values.ge(0).all().all()
        and np.isfinite(values).all().all()
        and x.skin.gt(0).all()
    ):
        raise ValueError("Invalid panel or pixel measurements")
    return x[x.panel.isin(["late", "restart"])].assign(ratio=x.lip / x.skin)
