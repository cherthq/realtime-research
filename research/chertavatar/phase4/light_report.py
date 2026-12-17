"""Check the output-layer diagnosis against the original blinded rate trial."""

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.grid import subjects
from phase3.records.common import KEY, SUBJECTS, cohort, finished

LAYERS = ("cubic", "bounded", "strength")


def export(root):
    info = finished(root, "brightness")
    if info["codec"] != finished(root, "outputrate")["codec"] or info["crf"] != 22:
        raise ValueError("Changed codec or coding rate")
    return {
        "light_path": pd.DataFrame(rows(root / "brightness", "sources.jsonl", "rows"))
    }


def analyze(t, prior, adjusted, people):
    x = t.copy()
    x["sample"] = x.key.str.startswith("case-").map(
        {True: "speech", False: "portraits"}
    )
    for k, keys, phases in (
        ("speech", subjects([2, 3, 4]), [0, 8, 16, 24]),
        ("portraits", SUBJECTS, [0]),
    ):
        cohort(
            x[x["sample"] == k],
            key=keys,
            shift=phases,
            method=LAYERS,
            mode=["rgb", "color", "avc"],
            panel=["all", "wall", "center"],
        )
    old = pd.concat([prior, adjusted, people])
    old = old[old.width.eq(640) & old.method.isin(LAYERS)]
    got = x[x["mode"].eq("avc") & x.panel.eq("all")]
    match = got.merge(
        old[KEY + ["step", "size", "frames"]],
        how="outer",
        on=KEY,
        validate="1:1",
        suffixes=("", "_past"),
    )
    if not (
        match.frames.eq(match.frames_past).all()
        and match.bytes.eq(match["size"]).all()
        and np.allclose(match.step, match.step_past, atol=1e-6)
        and x.groupby(KEY)[["bytes", "frames", "ticks", "seam_count"]]
        .nunique()
        .eq(1)
        .all()
        .all()
        and x.ticks.between(x.frames * 24 / 25 - 1, x.frames * 24 / 25 + 1).all()
        and x.seam_count.between((x.frames - 2) // 64, (x.frames - 1) // 64).all()
        and x.loudest.isin([0, 1]).all()
        and np.isfinite(x.select_dtypes("number")).all().all()
        and x.select_dtypes("number").ge(0).all().all()
        and x.peak.ge(x.step).all()
    ):
        raise ValueError("Display chain could not reproduce its original input")
    x["seam"] = x.seam.where(x.seam_count > 0)
    return (
        x.groupby(["sample", "panel", "mode", "method"])
        .agg(
            n=("key", "size"),
            step=("step", "median"),
            change=("jump", "median"),
            extra=("excess", "median"),
            rekey=("seam", "median"),
            inside=("inside", "median"),
            largest_at_cut=("loudest", "sum"),
        )
        .reset_index()
    )
