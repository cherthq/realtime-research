"""Report mirror and pixel tests independently of the original landmark gate."""

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort, finished

from .face_policy import TRIALS
from .face_score import ticks


def export(root):
    doc = finished(root, "mouthpixels")
    if doc["release"] or doc["crf"] != 22 or doc["trial"] != "fresh":
        raise ValueError("Different movie")
    d = pd.DataFrame(rows(root / "mouthpixels", "mirror.jsonl", "rows"))
    d["transition"] = d.tick.ne(0)
    columns = ["energy", "other", "residual"]
    if not d[columns].isna().eq(~d.transition, axis=0).all().all():
        raise ValueError("Missing paired differences")
    d[columns] = d[columns].fillna(0)
    return d.drop(columns="transition")


def evaluate(d):
    people, n, _ = TRIALS["fresh"]
    cohort(
        d,
        key=people,
        panel=["rgb", "coded"],
        tick=[t for s in range(0, n * 32, 64) for t in ticks(s)],
    )
    a = d.drop(columns=["key", "panel"])
    if not (
        np.isfinite(a).all().all()
        and a.ge(0).all().all()
        and a.n.ge(324).all()
        and d[d.tick == 0][["energy", "other", "residual"]].eq(0).all().all()
    ):
        raise ValueError("Missing or negative mouth observations")
    # Match the original material for gap range. For first differences
    # require both images of a pair to be outside the inserted pause.
    active = ~(d.tick // 32).between(n // 3, n // 2 - 1)
    onset = 32 * (n // 2)
    axis = ["panel", "key"]
    v = d[active].groupby(axis)
    q = v[["first", "second"]].quantile(0.95) - v[["first", "second"]].quantile(0.05)
    delta = (
        d[active & d.tick.ne(onset)]
        .groupby(axis)[["energy", "other", "residual"]]
        .sum()
    )
    out = pd.DataFrame(
        {
            "gap": q.second / q["first"],
            "change": np.sqrt(delta.other / delta.energy),
            "cosine": 0.5
            * (delta.energy + delta.other - delta.residual)
            / np.sqrt(delta.energy * delta.other),
            "mae": v.grey.mean(),
        }
    )
    if not np.isfinite(out).all().all() or out.cosine.abs().max() > 1.00001:
        raise ValueError("Invalid mouth difference comparison")
    return out


def check_upper(root):
    def original(study):
        d = pd.DataFrame(rows(root / study, "blocks.jsonl", "n"))
        return (
            d[d.method == "fixed"]
            .set_index(["portrait", "i"])
            .sort_index()[["sha", "sound", "latent", "noise", "rank"]]
        )

    if not original("upper").equals(original("fresh")):
        raise ValueError("Changed portrait, arm order or motion")
