"""Paired worker checks. Frame equivalence only has meaning along a common timeline."""

import json
from itertools import groupby

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort

from . import clock_report, waiting
from .stacked import LABELS

JOBS = ("stacked",)
STOP = "stackedcut"
SLAB = 32 * 512 * 384 * 3


def common(turns):
    """Include the shared part of the final idle packet sequence after a reply."""
    a, b = turns

    def schedule(row):
        if len(row["packets"]) != len(row["video_digests"]):
            raise ValueError("Wrong number of packet digests")
        return [(p[0], p[1], p[2], p[-1]) for p in row["packets"]]

    x, y = schedule(a), schedule(b)
    n = next(
        (i for i, (p, q) in enumerate(zip(x, y, strict=False)) if p != q),
        min(len(x), len(y)),
    )
    comparable = all(p[2] == 0 for p in x[n:] + y[n:]) and any(p[2] for p in x[:n])
    digests = a["video_digests"][:n], b["video_digests"][:n]
    diff = sum(i != j for i, j in zip(*digests, strict=True))
    return {
        "prefix": n,
        "same_plan": comparable,
        "total": max(len(x), len(y)),
        "different": diff,
        "complete": x == y,
        "same_all": x == y and diff == 0,
    }


def traces(root, job):
    info = json.loads((root / job / "counters.json").read_text())
    b = info["packed"]
    if not (
        b["verified"] > 0
        and b["fused"] > 0
        and b["verified"] == b["shapes"]
        and not b.get("fallback", 0)
        and info["staging_bytes"] == SLAB
    ):
        raise ValueError("Decoder or staging did not activate cleanly")
    samples = rows(root / job, "playback.jsonl", "turns")
    for r, w in zip(samples, info["work"], strict=True):
        if w["mode"] != r["mode"]:
            raise ValueError("A worker lease crossed the call boundary")
        r["work"] = w

    def key(r):
        return (r["name"], r["phase"])

    summaries = []
    for (name, phase), pair in groupby(sorted(samples, key=key), key=key):
        items = {r["mode"]: r for r in pair}
        a, d = [items[l] for l in LABELS]
        if any(v for k, v in a["work"].items() if k != "mode"):
            raise ValueError("Control borrowed optimized state")
        summaries.append(
            {
                "job": job,
                "case": name,
                "phase": phase,
                **common((a, d)),
                **{k: v for k, v in d["work"].items() if k != "mode"},
            }
        )
    return pd.DataFrame(summaries)


def export(root):
    d = clock_report.paired(root, LABELS, JOBS, STOP)
    return {
        **{"stacked_" + k: v for k, v in d.items()},
        "stacked_paths": pd.concat([traces(root, j) for j in (*JOBS, STOP)]),
    }


def validate(data):
    cohort(data[data.job.eq(JOBS[0])], case=waiting.SOURCES, phase=range(0, 32, 4))
    cohort(
        data[data.job.eq(STOP)], case=["answer"], phase=[16, 0, 24, 8, 20, 26, 30, 14]
    )
    if not (
        len(data) == 32
        and np.isfinite(data.drop(columns=["case", "job"])).all().all()
        and data[["expired", "write", "read", "consumed", "different"]]
        .ge(0)
        .all()
        .all()
        and data.issued.eq(data.expired + data.write + data.read).all()
        and data.issued.gt(0).all()
        and data.bytes.gt(0).all()
        and data.bytes.mod(SLAB).eq(0).all()
        and data.prefix.between(1, data.total).all()
        and data.different.le(data.prefix).all()
        and data.same_all.eq(data.complete & data.different.eq(0)).all()
    ):
        raise ValueError("Missing or inconsistent worker data")
    return data.groupby("job").sum(numeric_only=True)


def audit(load, assess):
    group = [
        load("stacked_" + k)
        for k in ("turns", "cuts", "sound", "movies", "source", "cut_source")
    ]
    assess(*group, modes=LABELS, jobs=JOBS, stop_job=STOP)
    summary = validate(load("stacked_paths"))
    print(summary.to_string())
    return summary


def counterfactual(root):
    """Try to reconstruct both discrepant streams from identical decoded inputs."""
    labels = LABELS
    refs = rows(root / "stacked", "playback.jsonl", "turns")
    observed = {r["mode"]: r for r in refs if r["name"] == "math" and r["phase"] == 0}
    base, fast = (observed[k]["video_digests"] for k in labels)
    # Fast and control can also start at a different time, or be identical.
    # A fresh run without this particular discrepancy cannot explain that pair.
    historical = len(base) == len(fast) == 13 and [
        i for i, (a, b) in enumerate(zip(base, fast, strict=True)) if a != b
    ] == [10, 11, 12]
    data = rows(root / "dissect", "playback.jsonl", "turns")
    counter = json.loads((root / "dissect/counters.json").read_text())
    if counter.get("thermal_us") != {"HW": 0, "SW": 0} or counter["replays"] <= 0:
        raise ValueError("Invalid counters")
    out = []
    for r in data:
        obs = r["wire_seams"]
        eligible = obs["onset"] == 169
        if (
            r["name"] != "math"
            or r["input_sha"] != observed["joint7"]["input_sha"]
            or not r["exact"]
        ):
            raise ValueError("Different input")
        if eligible and obs["keyframes"] != [False, True]:
            raise ValueError("Expected one keyframe only on retry")
        out.append(
            {
                "mode": r["mode"],
                "phase": r["phase"],
                "onset": obs["onset"],
                "attempts": obs.get("observed_attempts", 0),
                "historical": historical,
                "retry": historical and eligible and obs["retry"][:13] == base,
                "unbroken": historical and eligible and obs["baseline"][:13] == fast,
                "same_raw": eligible
                and len(
                    {
                        s["wire_seams"].get("full_rgb")
                        for s in data
                        if s["phase"] == r["phase"]
                    }
                )
                == 1,
                "matches": (
                    int(r["video_digests"][:13] == base)
                    - int(r["video_digests"][:13] == fast)
                )
                if historical and eligible
                else 0,
            }
        )
    return pd.DataFrame(out)


def verify_fork(out):
    cohort(out, mode=LABELS, phase=[0, 4, 8, 12])
    active = out.onset.eq(169)
    if not (
        out.attempts.gt(0).eq(active).all()
        and out.matches.isin([-1, 0, 1]).all()
        and out.historical.nunique() == 1
        and out.same_raw.le(active).all()
        and (out.retry | out.unbroken | out.matches.ne(0))
        .le(active & out.historical)
        .all()
    ):
        raise ValueError("Invalid same-RGB comparison")
    return out.groupby(["mode", "onset"]).agg(
        turns=("phase", "size"),
        historical=("historical", "all"),
        retry=("retry", "sum"),
        unbroken=("unbroken", "sum"),
        same_raw=("same_raw", "sum"),
    )
