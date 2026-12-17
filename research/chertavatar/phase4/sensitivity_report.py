"""Separate one-layer FP8 impulses from their propagation into the next block."""

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort, finished

from .natural import CASES
from .sensitivity_design import (
    ALL,
    NULL,
    PAIRED,
    SCREEN,
    SITES,
    STATS,
    choose,
    ranked,
    selection,
)


def export(root):
    selected = selection(root)
    done = finished(root, "sensitivity", thermal=True)
    data = pd.DataFrame(rows(root / "sensitivity", "response.jsonl", "rows"))
    controls = pd.DataFrame(rows(root / "precision", "clips.jsonl", "clips"))
    full = controls[controls["shift"].eq(0) & controls.method.isin(["joint", "fast"])]
    cohort(full, key=CASES, method=["joint", "fast"])
    expected = int(full.ms.map(len).sum() // 2 + len(CASES) * 2 * (len(SITES) + 1))
    if done["blocks"] != expected:
        raise ValueError("Unexpected intervention count")
    for name, indices in selected.items():
        data[name] = data.layer.isin(indices)
    return {"impulses": data}


def analyze(data):
    cohort(data, key=CASES, layer=SITES, horizon=[0, 1])
    scores = list(STATS)
    if not (
        data.start.eq(96).all()
        and np.isfinite(data[scores]).all().all()
        and data[scores].ge(0).all().all()
        and data[data.layer == NULL][scores].eq(0).all().all()
    ):
        raise ValueError("Unmatched restart or changed silent control")
    records = data[data.key.isin(SCREEN)].to_dict("records")
    for name, rev in (("protected", False), ("reverse", True)):
        if not data[name].eq(data.layer.isin(choose(records, reverse=rev))).all():
            raise ValueError("Selection not from design only")
    p = data.set_index(["key", "horizon", "layer"]).sort_index()
    if not p.xs((0, ALL), level=("horizon", "layer"))[scores].equals(
        p.xs((0, PAIRED), level=("horizon", "layer"))[scores]
    ):
        raise ValueError("The second block changed the committed first block")
    masks = {
        "all_once": data.layer.eq(ALL),
        "both": data.layer.eq(PAIRED),
        "spared": (data.layer >= 0) & ~data.protected,
        "lower": data.protected,
        "upper": data.reverse,
    }
    out = []
    for method, mask in masks.items():
        q = data[mask]
        for test, d in q.groupby(~q.key.isin(SCREEN)):
            for h, c in d.groupby("horizon"):
                out.append(
                    {
                        "method": method,
                        "test": test,
                        "horizon": h,
                        "n": len(c),
                        **c[scores].median().to_dict(),
                    }
                )
    return pd.DataFrame(out), ranked(records)
