"""Check data lineage before comparing long native and split trajectories."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort, finished

from . import lineage, long_sync
from . import repeated_report as rr
from . import trajectory_report as tr
from .trajectory import STUDIES

KEY = tr.KEY
JOBS = (*lineage.JOBS, rr.JOB)
TITLES = {**dict(zip(lineage.JOBS, lineage.JOBS, strict=True)), rr.JOB: "continuous"}


def source_controls(root, job):
    cfg = json.loads((root / job / "protocol.json").read_text())
    old = json.loads((root / rr.JOB / "protocol.json").read_text())
    outcome = finished(root, job, thermal=True)
    if not (
        cfg["study"] == job
        and cfg["pcm"] == old["pcm"]
        and cfg["context"] == 39
        and cfg["initial"] == 89
        and cfg["seed"] == old["seed"] == tr.SEED
        and cfg["period"] == lineage.PERIOD
        and tuple(cfg["arms"]) == lineage.METHODS
        and tuple(cfg["portraits"]) == tuple(tr.PEOPLE)
        and cfg["steps"] == int(job[-1])
        and cfg["adapter"] == (job == "lineage2")
        and cfg["blocks"] == tr.N
        and not outcome["release"]
    ):
        raise ValueError("Changed native trajectory settings")
    a = pd.DataFrame(rows(root / job, "blocks.jsonl", "n")).rename(
        columns={"portrait": "key"}
    )
    cohort(a, key=tr.PEOPLE, method=lineage.METHODS, i=range(tr.N))
    guards = rows(root / job, "guards.jsonl")
    starts = a[a.i == 0].set_index(KEY).sha
    if sorted(g["portrait"] for g in guards) != sorted(tr.PEOPLE) or any(
        g["seed"] != tr.SEED + tr.PEOPLE.index(g["portrait"])
        or any(g["proof"][k] != starts[g["portrait"], k] for k in lineage.METHODS)
        for g in guards
    ):
        raise ValueError("Incorrect first block")
    reference = rows(root / rr.JOB, "blocks.jsonl", "n")
    match = {
        (a["portrait"], a["i"]): a["noise"] for a in reference if a["method"] == "fixed"
    }
    if not (
        len(match) == tr.N * len(tr.PEOPLE)
        and a.silence.eq(a.i.between(8, 11)).all()
        and a.groupby(["key", "i"])["rank"].nunique().eq(2).all()
        and all(x.noise == match[x.key, x.i] for x in a.itertuples())
    ):
        raise ValueError("Changed random draws or unpaired cases")
    if job == "lineage2":
        reference_warm = {
            g["portrait"]: g["initial"] for g in rows(root / rr.JOB, "guards.jsonl")
        }
        if any(g["initial"] != reference_warm[g["portrait"]] for g in guards):
            raise ValueError("Different warmed student")
    return a[KEY + ["i", "rank", "total"]].assign(late=a.total.gt(1280).astype(int))


def export(root):
    result = {}
    tracks = []
    for job in JOBS:
        if job != rr.JOB:
            t = source_controls(root, job)
            result.update(tr.readout(root, job, job, t, lineage.METHODS))
            result[job + "_coded"] = rr.coded(root, job)
        tracks.append(
            pd.DataFrame(
                rows(root / (job + "-sync"), "alignment.jsonl", "rows")
            ).assign(job=job)
        )
    result["long_alignment"] = pd.concat(tracks, ignore_index=True)
    return result


def alignment(u, jobs=JOBS):
    if set(u.job) != set(jobs):
        raise ValueError("Lost a model on the audio comparison")
    for j in jobs:
        cohort(
            u[u.job == j],
            key=tr.PEOPLE,
            method=STUDIES[j],
            panel=long_sync.SECTIONS,
            injected=[-120, 0, 120, 2920],
        )
    if not (
        np.isfinite(u.select_dtypes("number")).all().all()
        and u.windows.ge(8).all()
        and u.groupby("panel").windows.nunique().eq(1).all()
        and u.distance.ge(u.best).all()
        and u.best.ge(0).all()
        and u.separation.ge(0).all()
        and u.lag_ms.isin(range(-240, 241, 40)).all()
        and np.allclose(u[u.lag_ms == 0].distance, u[u.lag_ms == 0].best)
    ):
        raise ValueError("Timing or support mismatch")
    idx = ["job", "method", "key", "panel"]
    z = u.pivot(index=idx, columns="injected", values="lag_ms")
    a = u[u.injected == 0].set_index(idx).sort_index()
    if not z[0].equals(a.lag_ms):
        raise ValueError("Mismatched lag")
    a = a.assign(shuffled=u[u.injected == 2920].set_index(idx).distance)
    for delay, side in [(-120, "left"), (120, "right")]:
        target = z[0] + delay
        eligible = target.abs() <= 240
        a[side + "_n"] = eligible
        a[side + "_ok"] = eligible & ((z[delay] - target).abs() <= 40)
    a["offset"] = a.lag_ms.abs()
    a["wrong"] = a.shuffled.gt(a.distance)
    a["shifts"] = a.left_n.astype(int) + a.right_n
    a["hit"] = a.left_ok.astype(int) + a.right_ok
    return a.reset_index()


def compare(load):
    lags = alignment(load("long_alignment"))
    timings = []
    records = []
    visuals = []
    metrics = []
    for job in JOBS:
        p = TITLES[job] + "_"
        timing, technical, motion, coded = [
            load(p + n) for n in ("timing", "scores", "motion", "coded")
        ]
        modes = STUDIES[job]
        split = job == rr.JOB
        rr.check_alignment(coded, modes, interventions=split)
        values, speed = tr.aligned(timing, technical, motion, modes, halves=split)
        summaries = speed.assign(
            job=job,
            first=timing.groupby("method")["front" if split else "total"].median(),
        )
        timings.append(summaries.reset_index())
        records.append(timing.assign(job=job))
        visuals.append(values.assign(job=job))
        metrics.append(coded[coded.threshold == 0.08].assign(job=job))
    speed = pd.concat(timings).set_index(["job", "method"])
    times = pd.concat(records)
    v = pd.concat(visuals)
    g = pd.concat(metrics)
    base = ("lineage4", "adaptive")
    checks = []
    for target in ("all", "transfer"):
        keys = v.loc[
            v.transfer if target == "transfer" else v.key.notna(), "key"
        ].unique()
        z = v[v.key.isin(keys)].set_index(["job", "method", "key"]).sort_index()
        w = (
            g[g.key.isin(keys)]
            .set_index(["job", "method", "key", "panel"])
            .sort_index()
        )
        a = (
            lags[lags.key.isin(keys)]
            .set_index(["job", "method", "key", "panel"])
            .sort_index()
        )
        rates = (
            times[times.key.isin(keys)]
            .groupby(["job", "method"])
            .agg(
                p50=("total", "median"),
                p95=("total", lambda x: x.quantile(0.95)),
                late=("late", "sum"),
            )
        )
        for mode, rate in rates.iterrows():
            x, b = z.loc[mode], z.loc[base]
            diff = (
                x[["quality", "large", "source", "last"]]
                - b[["quality", "large", "source", "last"]]
            ).median()
            ratio = (
                x[["head", "body", "step", "seam", "texture", "bytes"]]
                / b[["head", "body", "step", "seam", "texture", "bytes"]]
            ).median()
            d = w.loc[mode]
            body = float((d.spread / w.loc[base].spread).median())
            u = a.loc[mode].xs("whole", level="panel")
            y = a.loc[base].xs("whole", level="panel")
            gt = a.loc[mode]
            ref = a.loc[base]
            valid = (
                gt.hit.eq(gt.shifts).all()
                and ref.hit.eq(ref.shifts).all()
                and u.wrong.mean() >= 0.9
                and y.wrong.mean() >= 0.9
            )
            timing = (
                u.offset.mean() <= y.offset.mean() + 20
                and u.distance.mean() <= y.distance.mean() * 1.02
            )
            passed = (
                valid
                and timing
                and rate.late == 0
                and (rate[["p50", "p95"]] / rates.loc[base, ["p50", "p95"]])
                .le(0.75)
                .all()
                and diff[["source", "last"]].ge(-0.005).all()
                and diff[["quality", "large"]].ge(-0.50).all()
                and ratio[["head", "body"]].between(0.90, 1.15).all()
                and 0.9 <= body <= 1.15
                and ratio[["step", "seam"]].le(1.05).all()
                and d.lost.sum() == 0
                and x.mouth_n.eq(32 * tr.N).all()
                and (
                    d.groupby(level="panel")[["long", "active"]].sum()
                    <= w.loc[base].groupby(level="panel")[["long", "active"]].sum()
                )
                .all()
                .all()
            )
            read = d.xs("straight", level="panel")
            mirror = d.xs("trace", level="panel")
            checks.append(
                dict(
                    panel=target,
                    job=mode[0],
                    method=mode[1],
                    **rate.to_dict(),
                    **ratio.to_dict(),
                    **diff.to_dict(),
                    mouth=body,
                    duration=read["long"].sum(),
                    miss=read.active.sum(),
                    behind=mirror["long"].sum(),
                    suppressed=mirror.active.sum(),
                    missing=d.lost.sum(),
                    motion_n=x.body_n.sum(),
                    abs_lag=u.offset.mean(),
                    distance=u.distance.mean(),
                    shifts=gt.shifts.sum(),
                    recovered=gt.hit.sum(),
                    worse=u.wrong.sum(),
                    passed=passed,
                )
            )
    per_epoch = lags.groupby(["job", "method", "panel"]).agg(
        ms=("offset", "mean"),
        lag=("lag_ms", "median"),
        raw=("distance", "mean"),
        best=("best", "mean"),
        sep=("separation", "mean"),
        wrong=("wrong", "mean"),
        n=("shifts", "sum"),
        hit=("hit", "sum"),
    )
    return speed, pd.DataFrame(checks), per_epoch
