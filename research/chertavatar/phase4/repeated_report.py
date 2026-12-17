"""Post-codec readouts from repeated observed speech, a long pause and a restart."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort
from phase3.voice_clock import DIGITAL, mask

from . import episodes, trajectory_report
from .repeated import MODES

N = trajectory_report.N
BINS = (0.065, 0.080, 0.095)
PANELS = ("straight", "trace")
JOB = "rollgate"


def windows(n=N):
    """Mark actual zeros, including the natural silence around the insert."""
    nonzero = mask(n, DIGITAL)
    active = mask(n)
    pause = np.diff(np.r_[False, ~nonzero, False].astype(int))
    quiet = np.zeros(len(active), bool)
    first = np.zeros_like(quiet)
    last = np.zeros_like(quiet)
    for a, b in zip(np.flatnonzero(pause > 0), np.flatnonzero(pause < 0), strict=True):
        if b - a < 9:
            continue
        quiet[a + 3 : b - 5] = True
        first[b : b + 10] = True
        last[max(0, a - 10) : a] = True
    visible = np.flatnonzero((89 + np.arange(len(active))) % 25 != 24)
    return (
        visible,
        np.diff(np.r_[visible, len(active)]) * 40,
        quiet[visible],
        active[visible],
        (first & active)[visible],
        (last & active)[visible],
    )


def measure(series):
    shown, ms, q, active, first, last = windows()
    if (
        series.shape != (N * 32,)
        or not np.issubdtype(series.dtype, np.floating)
        or np.nanmin(series) < 0
    ):
        raise ValueError("Broken facial trace")
    g = series[shown]
    valid = np.isfinite(g)
    movement = np.nanquantile(g[active], [0.1, 0.9])
    for threshold in BINS:
        runs = episodes.events(q & valid & (g > threshold), ms)
        yield {
            "threshold": threshold,
            "lost": int((~valid).sum()),
            "long": int(runs[runs >= 160].sum()),
            "above": int(runs.sum()),
            "active": int(((g <= threshold) & active).sum()),
            "first": int(((g <= threshold) & first).sum()),
            "last": int(((g <= threshold) & last).sum()),
            "spread": movement[1] - movement[0],
        }


def export(root, job=JOB):
    prefix = {JOB: "continuous", "guardseed": "replica"}[job]
    tables = trajectory_report.export(root, job)
    mapping = json.loads((root / "lipsroi" / "regions.json").read_text())
    decisions = rows(root / job, "repeated.jsonl")
    weights = {}
    for item in decisions:
        key = item["portrait"]
        if (
            item["region"] != mapping[key]["region"]
            or item["counts"] != dict.fromkeys(MODES, 2 * (N + 1))
            or set(item["weights"]) != set(MODES)
            or key in weights
        ):
            raise ValueError("Wrong long-run gate or missing packet")
        weights[key] = item["weights"]
    if set(weights) != set(trajectory_report.PEOPLE):
        raise ValueError("Incomplete portrait control")
    tables[prefix + "_coded"] = coded(root, job, weights)
    return tables


def coded(root, job, weights=None):
    gops = {
        (e["key"], e["method"], e["i"]): e["bytes"]
        for e in rows(root / (job + "-view"), "gops.jsonl", "gops")
    }
    raw = rows(root / (job + "-mirror"), "mirror.jsonl", "rows")
    series = {}
    for r in raw:
        k, m, i = (r[a] for a in ("key", "method", "i"))
        if gops.pop((k, m, i)) != r["bytes"] or any(len(r[n]) != 64 for n in PANELS):
            raise ValueError("Not the same coded output")
        for p in PANELS:
            seq = series.setdefault((k, m, p), [])
            if len(seq) != 32 * i:
                raise ValueError("Out-of-order groups")
            seq.extend(r[p])
    if gops:
        raise ValueError("Incomplete decode")
    values = []
    for (k, m, p), seq in series.items():
        for y in measure(np.asarray(seq, float)):
            values.append(
                dict(
                    key=k,
                    method=m,
                    panel=p,
                    weight=weights[k][m] if weights is not None else 0,
                    **y,
                )
            )
    return pd.DataFrame(values)


def results(timings, scores, motion, d):
    v, speed = trajectory_report.aligned(timings, scores, motion, MODES)
    check_alignment(d, MODES)
    v = v[v.transfer]
    return compare(v, speed, d)


def check_alignment(d, modes, *, interventions=True):
    cohort(d, key=trajectory_report.PEOPLE, method=modes, panel=PANELS, threshold=BINS)
    shown, ms, q, active, first, last = windows()
    if not (
        np.isfinite(d.drop(columns=["key", "method", "panel"])).all().all()
        and d.lost.between(0, len(shown)).all()
        and d["long"].between(0, d.above).all()
        and d.above.le(ms[q].sum()).all()
        and (d["long"].mod(40).eq(0) & (d["long"].eq(0) | d["long"].ge(160))).all()
        and d.active.between(0, active.sum()).all()
        and d["first"].between(0, first.sum()).all()
        and d["last"].between(0, last.sum()).all()
        and d.groupby(["key", "method"]).weight.nunique().eq(1).all()
        and d.weight[d.method == "fixed"].eq(0).all()
        and (
            d.weight[d.method != "fixed"].gt(0).all()
            if interventions
            else d.weight.eq(0).all()
        )
    ):
        raise ValueError("Misaligned aperture evidence")


def compare(v, speed, d):
    keep = d[d.key.isin(v.key)]
    baseline = v[v.method == "fixed"].set_index("key")
    checks = []
    summaries = []
    for m in MODES:
        method = v[v.method == m].set_index("key")
        ratio = (
            method[["head", "body", "seam", "step", "bytes"]]
            / baseline[["head", "body", "seam", "step", "bytes"]]
        ).median()
        levels = (
            method[["quality", "large", "source", "last"]]
            - baseline[["quality", "large", "source", "last"]]
        ).median()
        pct = speed.at[m, "p95"] / speed.at["fixed", "p95"]
        valid = bool(
            ratio[["head", "body"]].between(0.90, 1.15).all()
            and ratio[["seam", "step", "bytes"]].le(1.05).all()
            and levels[["quality", "large"]].ge(-0.5).all()
            and levels[["source", "last"]].ge(-0.005).all()
            and pct <= 1.05
            and speed.at[m, "late"] == 0
            and v.mouth_n.eq(32 * N).all()
            and not d.lost.any()
        )
        for (p, t), group in keep.groupby(["panel", "threshold"]):
            a = group[group.method == m].set_index("key")
            b = group[group.method == "fixed"].set_index("key")
            ratio_range = (a.spread / b.spread).median()
            baseline_ms = b["long"].sum()
            measured = a["long"].sum()
            diff = a.active.sum() - b.active.sum()
            summaries.append(
                {
                    "method": m,
                    "panel": p,
                    "threshold": t,
                    "old": baseline_ms,
                    "observed": measured,
                    "miss_delta": diff,
                    "first": a["first"].sum() - b["first"].sum(),
                    "last": a["last"].sum() - b["last"].sum(),
                    "range_ratio": ratio_range,
                    "lost": a.lost.sum(),
                }
            )
            if t == 0.08:
                valid = bool(
                    valid
                    and baseline_ms > 0
                    and measured <= 0.75 * baseline_ms
                    and diff <= 0
                    and ratio_range >= 0.95
                )
        checks.append(
            {
                "method": m,
                **ratio.to_dict(),
                **levels.to_dict(),
                "cost": pct,
                "pass_all": valid and m in ("tailRamp", "hold28"),
            }
        )
    return speed, pd.DataFrame(checks).set_index("method"), pd.DataFrame(summaries)


def audit(load, prefix="continuous"):
    for s in results(
        *(load(prefix + "_" + name) for name in ("timing", "scores", "motion", "coded"))
    ):
        print(s.round(4).to_string())
