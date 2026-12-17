"""Numeric, model-free analysis of the video MLP and packed Q/K/V screens."""

import json

import numpy as np
import pandas as pd

from phase2 import video_block_tokens
from phase2.analyze import rows
from phase3.records.common import cohort, finished

SITES = (4, 22, 42)
MODES = ("bf16", "epilogue", "row", "fused", "fast", "up", "down")
PAIR = ["width", "layer", "step", "method"]
WIDTHS = (512, 768)
PROJECTIONS = ("bf16", "kvView", "qkvView", "qkvCopy")


def export(root, widths=WIDTHS, *, project=False):
    modes = PROJECTIONS if project else MODES
    stem = "projection" if project else "matrix"
    acc = []
    timings = []
    for width in widths:
        job = ("proj" if project else "kernel") + str(width)
        done = finished(root, job, thermal=True)
        s = json.loads((root / job / "protocol.json").read_text())
        t = rows(root / job, "batches.jsonl")
        if not (
            s["width"] == width
            and tuple(s["layers"]) == SITES
            and s["batch"] == 9
            and s["repeats"] == 12
            and tuple(s["methods"]) == modes
            and len(t) == done["batches"]
        ):
            raise ValueError("Missing call, changed replay count or invalid resolution")
        acc.extend(rows(root / job, "accuracy.jsonl"))
        timings.extend(t)
    return {stem + "_result": pd.DataFrame(acc), stem + "_times": pd.DataFrame(timings)}


def score(acc, timings, widths=WIDTHS, *, project=False):
    modes = PROJECTIONS if project else MODES
    design = {"layer": SITES, "method": modes, "step": range(4), "width": widths}
    cohort(acc, **design)
    cohort(timings, **design, repeat=range(12))
    size = acc.width.map({w: video_block_tokens(w, w * 3 // 4) for w in widths})
    control = acc[acc.method == "bf16"]
    if not (
        acc.rows.eq(acc.step.map({0: 3, 1: 1, 2: 0.5, 3: 0.5}) * size).all()
        and control.match.all()
        and acc.match.eq(acc.peak == 0).all()
        and acc.match.eq(acc.relative == 0).all()
        and np.isfinite(acc[["relative", "peak"]]).all().all()
        and acc[["relative", "peak"]].ge(0).all().all()
        and np.isfinite(timings.ms).all()
        and timings.ms.gt(0).all()
    ):
        raise ValueError("Invalid repeated dense video measurements")
    t = (
        timings.groupby(PAIR)
        .ms.agg(["median", lambda a: a.quantile(0.95)])
        .reset_index()
    )
    t = t.rename(columns={"median": "p50", "<lambda_0>": "p95"})
    t = t.merge(acc, on=PAIR, validate="1:1")
    means = (
        t.groupby(["width", "method"])
        .agg(
            time_ms=("p50", "sum"),
            peak_error=("relative", "max"),
            median_error=("relative", "median"),
            exact=("match", "sum"),
        )
        .reset_index()
    )
    front = t[t.step.isin([0, 1])].groupby(["width", "method"]).p50.sum()
    means = means.merge(
        front.rename("front_ms"), on=["width", "method"], validate="1:1"
    )
    baselines = means[means.method == "bf16"].set_index("width")
    means["speedup"] = means.width.map(baselines.time_ms) / means.time_ms
    means["front_ratio"] = means.width.map(baselines.front_ms) / means.front_ms
    means["eligible"] = (means.speedup >= 1 / 0.9) & (means.peak_error <= 0.08)
    if project:
        means["eligible"] = (
            means.method.eq("qkvCopy") & means.speedup.ge(1 / 0.9) & means.exact.eq(12)
        )
    # Service in a single block, measured at three actual layers.
    # No extrapolation to the whole network or independent callers.
    return t, means
