"""Reduce paired local playout records and independent H.264 displacement checks."""

import itertools
import json

import numpy as np
import pandas as pd

from .tables import dist, lines


def load(src):
    cfg = json.loads((src / "protocol.json").read_text())
    complete = json.loads((src / "complete.json").read_text())
    data = lines(src / "playback.jsonl")
    group = {}
    intended = set(itertools.product(cfg["traces"], cfg["phases"], cfg["methods"]))
    if (
        cfg["window_steps"] != 4
        or len(data) != complete["turns"]
        or len(data) != len(intended)
        or complete["phone"]
        or complete["release"]
    ):
        raise ValueError("Unmatched playout")
    for index, r in enumerate(data, 1):
        k = (r["name"], r["phase"], r["mode"])
        if k not in intended:
            raise ValueError("Invalid playout coverage")
        intended.remove(k)
        if not r["exact"] or r["errors"]:
            raise ValueError("Discontinuity in response")
        if r["cut_ms"] is None:
            if (
                r["input_sha"] != r["sent_sha"]
                or r["available_samples"] != r["sent_samples"]
            ):
                raise ValueError("Source not committed exactly once")
            if group.setdefault(k[:2], r["input_sha"]) != r["input_sha"]:
                raise ValueError("Not a paired response")
        stages = ["voice_ms", "context_slot_ms", "compute_ms", "delivery_ms", "play_ms"]
        if abs(sum(r[v] for v in stages) - r["delay_ms"]) > 0.005:
            raise ValueError("Stages did not telescope")
        if "answer_ms" in r:
            r["annotated_lo"], r["annotated_hi"] = r["answer_ms"]
        r["turn"] = index
        r["short"] = r["stats"].get("short_filter", 0)
        r["ready"] = r["stats"].get("ready_filter", 0)
    return pd.DataFrame(data)


def aggregate(src, ref="base7"):
    turns = load(src)
    shifted = turns.pivot(index=["name", "phase"], columns="mode", values="delay_ms")
    if ref not in shifted or shifted.isna().any().any():
        raise ValueError("Missing paired control")
    for (trace, mode), g in turns.groupby(["name", "mode"]):
        cut = g.cut_ms.notna()
        if cut.any() and not cut.all():
            raise ValueError("Do not combine interrupted trials with whole replies")
        row = {
            "run": src.name,
            "trace": trace,
            "mode": mode,
            "n": len(g),
            "gaps": int((g.gaps_ms > 0.01).sum()),
            "gap_max": g.gaps_ms.max(),
            "ordered": int(g.exact.sum()),
            "margin_missed": g.short.sum(),
            "margin_supplied": g.ready.sum(),
            "max_peak_gib": g.peak_bytes.max() / 2**30,
        }
        for metric in [
            "delay_ms",
            "video_ready_ms",
            "voice_ms",
            "context_slot_ms",
            "compute_ms",
            "delivery_ms",
            "play_ms",
            "arrival_jitter_p95",
        ]:
            row[metric] = np.median(g[metric])
        row["p95_ms"] = np.percentile(g.delay_ms, 95) if len(g) >= 20 else None
        row["max_ms"] = g.delay_ms.max()
        change = shifted.loc[trace, mode] - shifted.loc[trace, ref]
        row["paired_ms"] = change.median()
        row["earlier"] = int((change < 0).sum())
        if "annotated_lo" in g and g.annotated_lo.notna().any():
            row["lo_ms"] = g.annotated_lo.median()
            row["hi_ms"] = g.annotated_hi.median()
        if cut.all():
            row["max_remaining_peak"] = g.residual_peak.max()
            row["max_stale_ms"] = g.stale_video_ms.max()
            row["max_cut_error_ms"] = g.cut_error_ms.abs().max()
            row["max_dispatch_ms"] = g.mute_dispatch_ms.max()
            row["max_to_idle_ms"] = g.idle_ms.max()
            row["idle_unknown"] = int(g.idle_ms.isna().sum())
        else:
            row["speech_gaps"] = int((g.inserted_ms > 0.01).sum())
            row["speech_max_gap"] = g.inserted_ms.max()
            row["speech_overlap"] = g.overlap_ms.max()
            row["filter_peak"] = g.resample_peak.max()
            row["changed_samples"] = g.resample_changed.sum()
        yield row


def refresh(src):
    t = load(src).set_index("turn")
    data = lines(src / "updates.jsonl")
    if not data:
        raise ValueError("Missing updates")
    for r in data:
        a = r["heard"]
        stamps = r["at"]
        if (
            len(a) != 4
            or sorted(a) != a
            or a[0]
            or a[-1] > 7
            or r["updates"] != len(set(a)) - 1
            or len(stamps) != 4
            or stamps[0] != 0
            or sorted(stamps) != stamps
            or len(r["seen"]) != 4
            or any(
                (age is None) != (n == 0) or (age is not None and age < 0)
                for age, n in zip(r["seen"], a, strict=True)
            )
        ):
            raise ValueError("Invalid receipt")
        parent = t.loc[r["turn"]]
        if parent["mode"] not in ("flow0", "free0"):
            raise ValueError("Mixed streams")
        r.update(trace=parent["name"], mode=parent["mode"], final=a[-1])
    for (name, mode, part), g in pd.DataFrame(data).groupby(["trace", "mode", "side"]):
        yield {
            "job": src.name,
            "trace": name,
            "mode": mode,
            "side": part,
            "packets": len(g),
            "mean_updates": g.updates.mean(),
            "final_mean": g.final.mean(),
            "full": int((g.final == 7).sum()),
            "empty": int((g.final == 0).sum()),
            **dist(g.final),
        }


def sync(folder, n):
    observed = pd.read_csv(folder / "alignment.csv")
    if (
        len(observed) != n * 3
        or len(observed) != json.loads((folder / "complete.json").read_text())["rows"]
    ):
        raise ValueError("Missing playout alignments")
    for (trace, mode), group in observed.groupby(["name", "mode"]):
        m = group.pivot(index="phase", columns="injected", values="lag_ms")
        if m.isna().any().any() or set(m.columns) != {-120, 0, 120}:
            raise ValueError("Incomplete calibration")
        y = m[0]
        hits = ok = 0
        for d in (-120, 120):
            good = (y + d).abs() <= 240
            ok += int(good.sum())
            hits += int(((m[d] - y - d).abs().le(40) & good).sum())
        yield {
            "run": folder.name,
            "trace": trace,
            "mode": mode,
            "phases": len(m),
            "lag_ms": y.median(),
            "mean_abs_ms": y.abs().mean(),
            "max_abs_ms": y.abs().max(),
            "in_range": ok,
            "within_40": hits,
            "distance": group.loc[group.injected == 0, "distance"].mean(),
        }
