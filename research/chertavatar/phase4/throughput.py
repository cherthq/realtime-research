"""Paced 768-width comparisons and independent SDPA performance probes."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3 import panels
from phase3.records.common import KEY, cohort, finished, pairing
from phase3.records.compute import kernel_table

LAYERS = (4, 22, 42)
METHODS = ("default", "flash", "cudnn")
WIDE = ("native", "balance", "trimmed")
JOBS = ("ceiling", "packed768")


def compare(root):
    curves = []
    keys = [
        "seed",
        "offset",
        "pause",
        "first_ticks",
        "digest",
        "full_sha",
        "latent_sha",
        "noise_sha",
    ]
    base = None
    for job in JOBS:
        cfg = json.loads((root / job / "protocol.json").read_text())
        done = finished(root, job, thermal=True)
        if (
            done["clips"] != 24
            or done["eager"]
            or done["replays"] != 360
            or (cfg["width"], cfg["height"], cfg["rest_ms"], cfg["period_ms"])
            != (768, 576, 1500, 1280)
            or cfg["seed"] != 911
            or cfg["cases"] != [0, 1]
            or cfg["methods"] != list(WIDE)
            or cfg["shifts"] != [0, 8, 16, 24]
            or not cfg["freeze_text"]
            or cfg["cue_cache"]
            or cfg["reuse_history"] != (None if job == "ceiling" else "single")
            or cfg["prepared_audio"] != (None if job == "ceiling" else "graph")
            or bool(cfg["av_rows"]) != (job == "packed768")
        ):
            raise ValueError("Wrong packed comparison")
        data = pd.DataFrame(panels.validated(root, job)).set_index(KEY).sort_index()
        if base is None:
            base = data[keys]
        elif not data[keys].equals(base):
            raise ValueError("Mismatched RNG, state, pixels or onset")
        curves.append(pairing(root, job))
    return {
        "wide_reuse": pd.concat(curves, ignore_index=True),
        "wide_match": panels.exact_match(root, *JOBS, {m: m for m in WIDE}),
    }


def probes(root, width):
    job = f"sdp{width}"
    path = root / job
    cfg = json.loads((path / "protocol.json").read_text())
    done = finished(root, job, thermal=True)
    if (
        done["batches"] != 432
        or cfg["width"] != width
        or cfg["repeats"] != 12
        or cfg["layers"] != list(LAYERS)
        or cfg["batch"] != 9
        or cfg["methods"] != list(METHODS)
        or cfg["key"] != "case-1-call07"
        or cfg["torch"] != "2.7.1+cu128"
        or cfg["cudnn"] != 90701
    ):
        raise ValueError("Unmatched attention probe")

    def read(name):
        return pd.DataFrame(rows(path, name + ".jsonl")).rename(
            columns={"backend": "method"}
        )

    a = read("accuracy")
    if not a.strides.map(lambda g: len(g) == 3 and all(v[-1] == 1 for v in g)).all():
        raise ValueError("Unexpected stride")
    return a.drop(columns=["strides", "stride"]), read("batches")


def profiles(root):
    for job in ("prof512", "prof768"):
        p = json.loads((root / job / "protocol.json").read_text())
        if not (
            p["cache_schedule"]
            and p["av_rows"]
            and p["swap_cues"]
            and p["prepared_audio"] == "graph"
            and p["reuse_history"] == "single"
        ):
            raise ValueError("Packed kernels disabled")
    return kernel_table(root, ("prof512", "prof768"))


def export(root):
    result, runs = zip(*(probes(root, w) for w in (512, 768)), strict=True)
    return {
        **compare(root),
        "attention_error": pd.concat(result, ignore_index=True),
        "attention_cost": pd.concat(runs, ignore_index=True),
        "packed_kernels": profiles(root),
    }


def audit(speed, checks, errors, times, profile):
    cohort(speed, job=JOBS, method=WIDE)
    cohort(checks, job=["packed768"], method=WIDE)
    if not (
        checks[["pairs", "crop_equal", "full_comparable", "full_equal"]]
        .eq(8)
        .all()
        .all()
        and speed.blocks.eq(44).all()
        and speed.front95.ge(speed.front50).all()
        and speed.p95.ge(speed.p50).all()
        and speed.max_ms.ge(speed.front95).all()
        and (speed.late.between(0, 88)).all()
        and speed.peak_gib.between(20, 80).all()
        and speed.p50.gt(0).all()
    ):
        raise ValueError("Incomplete or invalid 768 comparison")
    levels = {"width": (512, 768), "layer": LAYERS, "step": range(4), "method": METHODS}
    cohort(errors, **levels)
    cohort(times, **levels, repeat=range(12))
    for t in errors, times:
        unit = (t.width // 32) * (t.width * 3 // 4 // 32)
        # Each video block spans four spatial maps. A front window uses
        # only half a block of K/V, but may have padding in its queries.
        if not (
            t.heads.eq(32).all()
            and t.n.isin([384, 768, 864, 1728, 2304, 5184]).all()
            and t.groupby(["width", "step"])[["n", "m"]].nunique().eq(1).all().all()
            and t.m.ge(8 * unit).all()
            and t.m.le(12 * unit).all()
        ):
            raise ValueError("Unexpected video attention shape")
    on = [*levels, "n", "m"]
    if not (
        errors[on]
        .sort_values(on)
        .reset_index(drop=True)
        .equals(times[on].drop_duplicates().sort_values(on).reset_index(drop=True))
        and errors.loc[errors.method == "default", "match"].all()
        and errors.match.eq(errors.rel.eq(0)).all()
        and errors[["rel", "maximum"]].ge(0).all().all()
        and np.isfinite(errors[["rel", "maximum"]]).all().all()
        and np.isfinite(times.ms).all()
        and times.ms.gt(0).all()
    ):
        raise ValueError("Invalid attention replay")
    if not (
        set(profile.job) == {"prof512", "prof768"}
        and profile.groupby("job").tick.agg(set).map(lambda x: x == {64, 80}).all()
        and profile.ms.ge(0).all()
        and profile.calls.gt(0).all()
        and not profile.duplicated(["job", "tick", "method"]).any()
    ):
        raise ValueError("Missing device traces")
    grouped = times.groupby(list(levels)).ms.median().reset_index()
    costs = grouped.groupby(["width", "method"]).ms.sum().rename("ms").to_frame()
    costs["max_relative"] = errors.groupby(["width", "method"]).rel.max()
    costs["ratio"] = costs.ms / costs.xs("default", level="method").ms
    costs["candidate"] = (costs.ratio <= 0.90) & (costs.max_relative <= 0.01)
    return costs.reset_index()
