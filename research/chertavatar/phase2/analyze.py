"""Reduce completed, paired experiments. Never pool different input markers."""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from phase1 import movement, timing


def rows(folder, filename, field=None):
    done = json.loads((folder / "complete.json").read_text())
    data = [json.loads(line) for line in (folder / filename).read_text().splitlines()]
    if not data or (field and len(data) != done[field]):
        raise ValueError(f"Missing rows in {folder.name}")
    return data


def check_design(folder, records, axes):
    """Reject a missing pair even if a truncated completion count looks valid."""
    protocol = json.loads((folder / "protocol.json").read_text())
    expected = set(itertools.product(*(protocol[p] for p in axes)))
    actual = {tuple(r[k] for k in axes.values()) for r in records}
    if expected != actual or len(actual) != len(records):
        raise ValueError(f"Incomplete or duplicated trials in {folder.name}")


def windows(root, runs):
    measurements = []
    passes = defaultdict(list)
    for job in runs:
        records = rows(root / job, "clips.jsonl", "clips")
        config = json.loads((root / job / "protocol.json").read_text())
        expected = len(config["cases"]) * len(config["shifts"]) * len(config["methods"])
        if len(records) != expected or {r["method"] for r in records} != set(
            config["methods"]
        ):
            raise ValueError("Incomplete render panel")
        scored = rows(root / (job + "-sc"), "metrics.jsonl", "clips")
        if len(records) != len(scored):
            raise ValueError("Missing scored video")
        for raw, r in zip(records, scored, strict=True):
            if not all(
                raw[k] == r[k] for k in ("method", "key", "digest", "shift", "offset")
            ):
                raise ValueError("Unmatched video record")
            ticks = np.arange(len(r["gaps"]))
            keep = ticks[(89 + r["offset"] + ticks) % 25 != 24]
            motion = movement(r)
            t = timing(r, keep)
            m = r["method"]
            passes[m, r["stress"]].extend(r["ms"])
            n = r["first_ticks"] if "+" in m else 39
            measurements.append(
                {
                    "key": r["key"],
                    "shift": r["shift"],
                    "method": m,
                    "look_ms": n * 40,
                    "head": motion["head"].median(),
                    "shoulder": motion["shoulder"].median(),
                    "background": motion["background"].median(),
                    "hash": r["full_sha"],
                    "noise": r["noise_sha"],
                    "stress": r["stress"],
                    **t,
                }
            )
    frame = pd.DataFrame(measurements)
    keys = ["key", "shift"]
    if (
        frame.duplicated([*keys, "method"]).any()
        or frame.groupby(keys).size().min() != frame.method.nunique()
    ):
        raise ValueError("Unpaired window test")
    ref = frame[frame.method == "temporary"].set_index(keys)
    joint = frame[frame.method == "two"].set_index(keys)
    if ref.empty:
        raise ValueError("No temporary control")
    summary = []
    for (method, stress), group in frame.groupby(["method", "stress"]):
        data = group.set_index(keys)
        base = ref.loc[data.index]
        control = (joint if not joint.empty else ref).loc[data.index]
        if not (data.noise == base.noise).all():
            raise ValueError("Diverging noise stream")
        packets = np.array(passes[method, stress])
        step = int(method.split("+")[0]) if "+" in method else 32
        summary.append(
            {
                "method": method,
                "stress": stress,
                "clips": len(group),
                "input_ms": int(data.look_ms.iloc[0]),
                "packets": len(packets),
                "p50_render": np.median(packets),
                "p95_render": np.percentile(packets, 95),
                "generated_fps": 1000 * step / packets.mean(),
                "late": sum(packets > step * 40),
                "same_rgb": sum(data["hash"] == base["hash"]),
                "mouth_abs_ms": data.absolute.median(),
                "mouth_abs_p95": data.absolute.quantile(0.95)
                if len(data) >= 20
                else None,
                "uncensored_ms": data.loc[
                    (data.edge == 0) & (data.ref_edge == 0), "absolute"
                ].median(),
                "censored": int(data.edge.sum()),
                "ref_censored": int(data.ref_edge.sum()),
                "missing": int(data.missing.sum()),
                "misses": int(data.miss.sum()),
                "quiet_open": int(data.false_open.sum()),
                "quiet_ticks": int(data.quiet_n.sum()),
                "range_losses": sum(data.excursion < 0.8 * control.excursion),
                "range_vs": str(control.method.iloc[0]),
                "head": data["head"].median(),
                "shoulder": data.shoulder.median(),
                "background": data.background.median(),
            }
        )
    return pd.DataFrame(summary)


def playback(root, runs):
    entries = []
    for run in runs:
        records = rows(root / run, "playback.jsonl", "turns")
        check_design(
            root / run,
            records,
            {"traces": "name", "methods": "mode", "phases": "phase"},
        )
        for r in records:
            if r["cut_ms"] is not None:
                raise ValueError("Interruption trials are separate")
            if r["stages"] and abs(sum(r["stages"].values()) - r["delay_ms"]) > 0.1:
                raise ValueError("Inconsistent latency stages")
            bounds = r.get("answer_ms", (None, None))
            entries.append(
                {
                    "case": r["name"],
                    "phase": r["phase"],
                    "mode": r["mode"],
                    "input_sha": r["input_sha"],
                    "delay": r["delay_ms"],
                    "answer_low": bounds[0],
                    "answer_high": bounds[1],
                    "inserted": r["inserted_ms"],
                    "overlap": r["overlap_ms"],
                    "resample_peak": r["resample_peak"],
                    "peak_gib": r["peak_bytes"] / 2**30,
                    "jitter": r["arrival_jitter_p95"],
                    "partitioned": int(bool(r["stages"])),
                    "gaps": r["gaps_ms"],
                    "exact": r["exact"]
                    and not r["errors"]
                    and r["input_sha"] == r["sent_sha"],
                    "late": r["stats"].get("late_branch", 0),
                    "replaced": r["stats"].get("replaced", 0),
                    **(r["stages"] or {}),
                }
            )
    data = pd.DataFrame(entries)
    key = ["case", "phase"]
    if (
        data.duplicated([*key, "mode"]).any()
        or data.groupby(key).size().min() != data["mode"].nunique()
        or data.groupby(key).input_sha.nunique().max() != 1
    ):
        raise ValueError("Incomplete, duplicate or mismatched input pairs")
    base = data[data["mode"] == "two"].set_index(key)
    if base.empty:
        raise ValueError("Missing native control")
    summary = []
    for (name, mode), group in data.groupby(["case", "mode"]):
        g = group.set_index(key)
        diff = base.loc[g.index].delay - g.delay
        summary.append(
            {
                "source": name,
                "mode": mode,
                "n": len(g),
                "p50_ms": g.delay.median(),
                "p95_ms": g.delay.quantile(0.95) if len(g) >= 20 else None,
                "answer_low": g.answer_low.median()
                if g.answer_low.notna().all()
                else None,
                "answer_high": g.answer_high.median()
                if g.answer_high.notna().all()
                else None,
                "delta_med": diff.median(),
                "faster": sum(diff > 1),
                "slower": sum(diff < -1),
                "lost_pcm": sum(~g.exact),
                "gaps": sum(g.gaps > 0.05),
                "max_gap_ms": g.gaps.max(),
                "max_insert_ms": g.inserted.max(),
                "max_overlap_ms": g.overlap.max(),
                "max_filter_error": g.resample_peak.max(),
                "peak_gib": g.peak_gib.max(),
                "worst_arrival_p95": g.jitter.max(),
                "partitions": g.partitioned.sum(),
                "rewind": g.replaced.sum(),
                "late": g.late.sum(),
                **{
                    k: g[k].median()
                    for k in (
                        "voice",
                        "context",
                        "slot",
                        "render",
                        "overhead",
                        "hold",
                        "queue",
                        "leading",
                    )
                    if k in g
                },
            }
        )
    return pd.DataFrame(summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["windows", "playback"])
    parser.add_argument("root", type=Path)
    parser.add_argument("jobs", nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    table = (windows if args.kind == "windows" else playback)(args.root, args.jobs)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if args.out:
        table.to_csv(args.out, index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
