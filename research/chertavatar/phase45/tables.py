"""Summarize private traces. No image, landmark, waveform or credentials export."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import intervals
from .pair import compare, read
from .stability import analyze


def lines(file):
    return [json.loads(row) for row in file.read_text().splitlines()]


def dist(col):
    a = np.asarray(col, dtype=float)
    if not np.isfinite(a).all() or not a.size:
        raise ValueError("Incomplete timings")
    p = np.quantile(a, [0.5, 0.95, 1])
    return dict(zip(("p50", "p95", "max"), p, strict=True))


def paired(root, jobs):
    """One estimate per matching portrait and seed, not per generated frame."""
    data = [r for name in jobs for r in compare(root / name)]
    result = pd.DataFrame(intervals.exact(data))
    if set(result.job) != set(jobs):
        raise ValueError("Missing timing pairs")
    return result, pd.DataFrame(data)


def rates(root, names):
    for job in names:
        cfg, info, values = read(root / job)
        stats = info.get("stats", {})
        data = pd.DataFrame(values.values())
        for arm, t in data.groupby("method"):
            rec = {
                "job": job,
                "arm": arm,
                "steps": cfg["steps"],
                "width": cfg.get("width", 512),
                "height": cfg.get("height", 384),
                "blocks": len(t),
                "portraits": t.portrait.nunique(),
                "peak_gib": info["peak"] / 2**30,
                "reserved_gib": info.get("reserved", np.nan) / 2**30,
                "text_gib": stats.get("text_bytes", 0) / 2**30,
                "logical_text_gib": stats.get("logical_bytes", np.nan) / 2**30,
                "pinned_gib": stats.get("pinned_bytes", 0) / 2**30,
                "verified_kv": stats.get("checked", 0),
                "transfer": stats.get("transfer_policy"),
                "switches": stats.get("cue_switches", 0),
            }
            halves = arm in ("split", "fast")
            if halves:
                np.testing.assert_allclose(t.ms, t.front + t.back, rtol=1e-6)
            for metric in ["ms", "front", "back"]:
                if metric != "ms" and not halves:
                    continue
                arr = t[metric]
                if arr.min() <= 0:
                    raise ValueError("Missing measurement")
                rec.update({metric + "_" + k: v for k, v in dist(arr).items()})
                rec[metric + "_late"] = int(
                    sum(arr > (1280 if metric == "ms" else 640))
                )
            rec["ticks_per_active_second"] = len(t) * 32000 / t.ms.sum()
            yield rec


def recoveries(root, names):
    base = None
    for name in names:
        src = root / name
        cfg = json.loads((src / "complete.json").read_text())
        table = pd.DataFrame(lines(src / "replay.jsonl")).sort_values(
            ["who", "source", "edit"]
        )
        spec = ["who", "source", "edit"]
        if (
            cfg["samples"] != len(table)
            or table.duplicated(spec).any()
            or len(table) != 16
            or (table.stale == table.suffix).any()
            or set(table.cut_step) != {1, 2, 3, 4}
        ):
            raise ValueError("Invalid rewind check")
        cols = spec + [
            "prefix",
            "suffix",
            "state",
            "cut",
            "pcm",
            "stale",
            "alternate",
            "cut_step",
        ]
        if base is None:
            base = table[cols].copy()
        elif not base.equals(table[cols]):
            raise ValueError("Replays disagree")
        for row in table.to_dict("records"):
            yield {
                "job": name,
                **{
                    k: row[k]
                    for k in spec
                    + ["cut", "alternate", "cut_step", "front", "repair", "cancel_ms"]
                },
                "peak_gib": cfg["peak"] / 2**30,
                "writes": cfg["counters"]["write"],
            }


def delivery(frame, expected_cases=3):
    keys = ["job", "mode", "transit", "stress"]
    if frame.duplicated(keys + ["case", "phase"]).any():
        raise ValueError("Duplicate replay")
    for tags, d in frame.groupby(keys):
        seen = set(zip(d.case, d.phase, strict=True))
        if d.case.nunique() != expected_cases or seen != {
            (c, i) for c in d.case.unique() for i in range(32)
        }:
            raise ValueError("Missing replay")
        yield {
            **dict(zip(keys, tags, strict=True)),
            "n": len(d),
            **dist(d["first"]),
            "gaps": int(sum(d.stall > 0.01)),
            "gap_max": d.stall.max(),
            "late": d.late.sum(),
            "over_160_ms": int(sum(d.max_tail > 160.01)),
            "max_tail": d.max_tail.max(),
            "peak": d.peak.max(),
            "total_median": d.total.median(),
        }


def alignment(root, names):
    for name in names:
        src = root / name
        samples = pd.read_csv(src / "alignment.csv")
        if len(samples) != json.loads((src / "complete.json").read_text())["rows"]:
            raise ValueError("Incomplete scoring")
        if samples.duplicated(["key", "arm", "section", "injected"]).any():
            raise ValueError("Duplicate SyncNet measurement")
        for group, people in [("dev", intervals.DEV), ("transfer", intervals.TRANSFER)]:
            part = samples[samples.key.isin(people)]
            if not len(part):
                continue
            for (arm, section), v in part.groupby(["arm", "section"]):
                views = v.pivot(index="key", columns="injected", values="lag_ms")
                if (
                    set(views.columns) != {-120, 0, 120, 2920}
                    or set(views.index) != set(people)
                    or views.isna().any().any()
                ):
                    raise ValueError("Missing calibration offset")
                truth = v.loc[v.injected == 0].set_index("key")
                err = views[0]
                wrong = v.loc[v.injected == 2920].set_index("key").distance
                zero = truth.distance
                in_range = matched = 0
                for d in [-120, 120]:
                    valid = abs(err + d) <= 240
                    in_range += valid.sum()
                    matched += (valid & (abs(views[d] - err - d) <= 40)).sum()
                yield {
                    "job": name,
                    "arm": arm,
                    "section": section,
                    "panel": group,
                    "n": len(err),
                    "mean_abs_lag": abs(err).mean(),
                    "median_ms": err.median(),
                    "distance": zero.mean(),
                    "score_gap": truth.separation.mean(),
                    "max_abs_lag": abs(err).max(),
                    "offsets": in_range,
                    "within_40": matched,
                    "wrong_worse": int(((wrong - zero) > 0).sum()),
                    "code_bytes": int(truth.bytes.sum()),
                }


def frame_quality(root, jobs):
    for label in jobs:
        for metric in ["native", "appearance"]:
            t = pd.read_csv(root / (metric + label) / "quality.csv")
            if (
                t.duplicated(["key", "arm", "block", "tick"]).any()
                or not np.isfinite(t.score).all()
            ):
                raise ValueError("Invalid frame metric")
            if set(t.measure) != {metric}:
                raise ValueError("Wrong metric")
            for key, arm in t.groupby("key"):
                y = arm.pivot(index=["block", "tick"], columns="arm", values="score")
                if y.isna().any().any() or len(y) != (
                    48 if metric == "native" else 192
                ):
                    raise ValueError("Unpaired picture")
                for condition, val in y.mean(axis=0).items():
                    yield {
                        "job": label,
                        "metric": "MUSIQ" if metric == "native" else "DINOv2_S14",
                        "key": key,
                        "arm": condition,
                        "n": len(y),
                        "mean": val,
                    }


def sustained(root, tails):
    stats = []
    curves = []
    marks = []
    for tail in tails:
        a, b = analyze(root, tail)
        stats.append(a)
        curves += b
        records = pd.read_csv(root / ("drift" + tail) / "marks.csv")
        if list(records.sec) != [5, 30, 60, 300, 600, 1800]:
            raise ValueError("Missing milestones")
        marks.append(records)
    return (
        pd.DataFrame(stats),
        pd.DataFrame(curves),
        pd.concat(marks, ignore_index=True),
    )


def save(path, data):
    t = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    if t.empty or t.columns.duplicated().any():
        raise ValueError("Unexpected table")
    t.to_csv(Path(path), index=False, lineterminator="\n", float_format="%.7g")
