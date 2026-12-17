"""Out-of-phase replay across geometries, with one exact engine layout."""

from itertools import combinations

import numpy as np
import pandas as pd

from phase2.analyze import window_trials
from phase3.media_clock import correct
from phase3.records.common import cohort, finished, pairing

from . import combined_report as layout
from .natural import CASES

MOTION = ["head", "shoulder", "excursion"]
EVENTS = ["false_open", "missed_active", "no_closure"]
FIELDS = [*MOTION, *EVENTS, "quiet_n", "word_mae", "missing", "stress"]


def read(root, job):
    width = layout.WIDTHS[job]
    if finished(root, job + "-sc").get("common_grid") != [512, 384]:
        raise ValueError("Motion not measured on the common grid")
    _, packets = layout.read(root, job)
    p = packets[packets.method.eq("layout")]
    pairs = p.groupby([*layout.MARKS, p.tick // 32]).ms.sum()
    speed = (
        pairing(root, job)
        .query("method == 'layout'")
        .assign(width=width, pair_late=int(pairs.gt(1280).sum()), slow_pair=pairs.max())
    )
    data, _ = window_trials(
        root, [job], stride=lambda _: 16, reference="layout", align=correct
    )
    motion = data[data.method.eq("layout")].set_index(list(layout.MARKS))
    image = layout.measured_grid(root, job, "layout", job, keys=CASES)
    if not image.index.equals(motion.index.sort_values()):
        raise ValueError("Incomplete motion screen")
    full = (
        image.drop(columns=["noise_sha", "digest", "method"])
        .rename(columns={"missing": "shape_missing"})
        .join(motion[FIELDS], validate="1:1")
        .reset_index()
        .assign(width=width)
    )
    return full, speed


def export(root):
    frames, costs = zip(*(read(root, job) for job in layout.WIDTHS))
    return {
        "grid_images": pd.concat(frames, ignore_index=True),
        "grid_cost": pd.concat(costs, ignore_index=True),
    }


def evaluate(frames, costs):
    widths = list(layout.WIDTHS.values())
    cohort(frames, key=CASES, shift=layout.HELD, width=widths)
    cohort(costs, width=widths)
    cost = costs.set_index("width")
    if not (
        np.isfinite(frames.select_dtypes("number")).all().all()
        and np.isfinite(cost.select_dtypes("number")).all().all()
        and frames.groupby(list(layout.MARKS))[["seed", "offset", "quiet_n"]]
        .nunique()
        .eq(1)
        .all()
        .all()
        and frames.stress.eq(~frames.key.str.startswith("case-1-")).all()
        and frames[["lag", "speech"]].mod(40).eq(0).all().all()
        and frames[[*MOTION, "movement", "score640", "score512"]].gt(0).all().all()
        and frames[EVENTS + ["missing", "shape_missing"]].ge(0).all().all()
        and frames.false_open.le(frames.quiet_n).all()
        and cost.blocks.eq(160).all()
        and cost.late.gt(0).eq(cost.max_ms.gt(640)).all()
        and cost.pair_late.gt(0).eq(cost.slow_pair.gt(1280)).all()
        and cost.method.eq("layout").all()
        and cost.job.to_dict() == {v: k for k, v in layout.WIDTHS.items()}
    ):
        raise ValueError("Unreliable size comparison")
    result = []
    for a, b in combinations(widths, 2):
        panel = frames.set_index([*layout.MARKS, "width"]).sort_index()
        left, right = (panel.xs(w, level="width") for w in (a, b))
        iq = right.score640 - left.score640
        gain = (right.score512 - left.score512).median()
        keys = iq.index.get_level_values("key")
        low = iq.groupby(keys.str[-6:]).median().min()
        try_larger = (
            iq.median() >= 0.5 and (iq > 0).sum() >= 24 and gain > 0 and low > 0
        )
        row = {
            "small": a,
            "large": b,
            "delta640": iq.median(),
            "wins640": iq.gt(0).sum(),
            "delta512": gain,
            "weakest_portrait": low,
            "positive_sources": int(iq.groupby(keys.str[5]).median().gt(0).sum()),
            "detail": try_larger,
            "within": cost.loc[b, "late"] == cost.loc[b, "pair_late"] == 0,
            "tracking": right[["missing", "shape_missing"]].eq(0).all().all(),
        }
        for label, stress in [("clean", False), ("stress", True)]:
            x, y = (z[z.stress.eq(stress)] for z in (left, right))
            row[label + "_motion"] = (y[MOTION].median() / x[MOTION].median()).min()
            row[label + "_lag"] = y.speech.abs().mean() - x.speech.abs().mean()
            row[label + "_events"] = bool(y[EVENTS].sum().le(x[EVENTS].sum()).all())
            row[label] = (
                row[label + "_motion"] >= 0.90
                and row[label + "_lag"] <= 5.000001
                and row[label + "_events"]
            )
        row["passes"] = all(
            row[k] for k in ("clean", "stress", "tracking", "within", "detail")
        )
        result.append(row)
    return pd.DataFrame(result)
