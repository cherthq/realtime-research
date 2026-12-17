"""Reduce completed, paired experiments. Never pool different input markers."""

import argparse
import itertools
import json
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
    if any(not protocol[p] or len(set(protocol[p])) != len(protocol[p]) for p in axes):
        raise ValueError("Empty or duplicated protocol axis")
    expected = set(itertools.product(*(protocol[p] for p in axes)))
    actual = {tuple(r[k] for k in axes.values()) for r in records}
    if expected != actual or len(actual) != len(records):
        raise ValueError(f"Incomplete or duplicated trials in {folder.name}")


def packet_ticks(method):
    if method == "cue7":
        return 16
    return int(method.split("+")[0]) if "+" in method else 32


def window_trials(
    root, runs, *, stride=packet_ticks, reference="temporary", align=None
):
    measurements = []
    packets = []
    for job in runs:
        records = rows(root / job, "clips.jsonl", "clips")
        ids = json.loads(
            (Path(__file__).parents[1] / "replay" / "cases.json").read_text()
        )
        indexed = {d["key"]: i for i, d in enumerate(ids)}
        check_design(
            root / job,
            [dict(r, index=indexed[r["key"]]) for r in records],
            {"cases": "index", "shifts": "shift", "methods": "method"},
        )
        scored = rows(root / (job + "-sc"), "metrics.jsonl", "clips")
        if len(records) != len(scored):
            raise ValueError("Missing scored video")
        details = iter(rows(root / job, "packets.jsonl"))
        for raw, r in zip(records, scored, strict=True):
            if any(r.get(k) != v for k, v in raw.items()):
                raise ValueError("Unmatched video record")
            ticks = np.arange(len(r["gaps"]))
            keep = ticks[(89 + r["offset"] + ticks) % 25 != 24]
            motion = movement(r)
            t = timing(align(r) if align else r, keep)
            m = r["method"]
            for i, ms in enumerate(r["ms"]):
                part = next(details, None)
                if not part or (
                    any(part[k] != raw[k] for k in ("key", "shift", "method"))
                    or part["ms"] != ms
                    or part["tick"] != i * stride(m)
                ):
                    raise ValueError("Unmatched packet")
                # For the old joined pair, the stage timer observes the
                # second half only. Retain its wall time and omit the stages.
                stages = part["stages"] if m != "temporary" else {}
                packets.append(
                    {
                        "key": r["key"],
                        "method": m,
                        "stress": r["stress"],
                        "shift": r["shift"],
                        "tick": part["tick"],
                        "ms": ms,
                        "denoise": stages.get("denoise"),
                        "decode": stages.get("video_decode"),
                    }
                )
            n = r["first_ticks"]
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
        if next(details, None) is not None:
            raise ValueError("Extra packet timing")
    frame = pd.DataFrame(measurements)
    keys = ["key", "shift"]
    if frame.groupby(keys).noise.nunique().max() != 1:
        raise ValueError("Diverging noise stream")
    ref = frame[frame.method == reference].set_index(keys)
    if ref.empty or ref.index.has_duplicates:
        raise ValueError(f"Need one {reference} control per clip")
    frame["same_rgb"] = (
        frame["hash"].to_numpy()
        == ref.loc[frame.set_index(keys).index, "hash"].to_numpy()
    )
    return frame.drop(columns=["hash", "noise"]), pd.DataFrame(packets)


def window_summary(frame, timings):
    keys = ["key", "shift"]
    if (
        frame.duplicated([*keys, "method"]).any()
        or frame.groupby(keys).size().min() != frame.method.nunique()
    ):
        raise ValueError("Unpaired window test")
    id_cols = [*keys, "method", "stress"]
    frames = frame.set_index(id_cols).index
    grouped = timings.groupby(id_cols)
    lengths = grouped.size()
    if (
        not frames.sort_values().equals(lengths.index.sort_values())
        or not timings.ms.gt(0).all()
        or timings.duplicated([*id_cols, "tick"]).any()
        or not (grouped.cumcount() * timings.method.map(packet_ticks))
        .eq(timings.tick)
        .all()
    ):
        raise ValueError("Missing, duplicated or out-of-order packet timings")
    blocks_per_clip = lengths * lengths.index.get_level_values("method").map(
        packet_ticks
    )
    if (blocks_per_clip % 32).any() or blocks_per_clip.groupby(
        level=keys
    ).nunique().max() != 1:
        raise ValueError("Mismatched clip durations")
    passes = {
        k: g.sort_values([*keys, "tick"]).ms.to_numpy()
        for k, g in timings.groupby(["method", "stress"])
    }
    ref = frame[frame.method == "temporary"].set_index(keys)
    joint = frame[frame.method == "two"].set_index(keys)
    if ref.empty:
        raise ValueError("No temporary control")
    summary = []
    for (method, stress), group in frame.groupby(["method", "stress"]):
        data = group.set_index(keys)
        control = (joint if not joint.empty else ref).loc[data.index]
        packets = passes[method, stress]
        step = packet_ticks(method)
        blocks = packets.reshape(-1, 32 // step).sum(axis=1)
        control_passes = passes[control.method.iloc[0], stress]
        if len(blocks) != len(control_passes):
            raise ValueError("Unequal native durations in timing panel")
        control_p95 = np.percentile(control_passes, 95)
        summary.append(
            {
                "method": method,
                "stress": stress,
                "clips": len(group),
                "input_ms": int(data.look_ms.iloc[0]),
                "packets": len(packets),
                "p50_render": np.median(packets),
                "p95_render": np.percentile(packets, 95),
                "per_32_p95": np.percentile(blocks, 95),
                "per_32_ratio": np.percentile(blocks, 95) / control_p95,
                "generated_fps": 1000 * step / packets.mean(),
                "late": sum(packets > step * 40),
                "same_rgb": int(data.same_rgb.sum()),
                "mouth_abs_ms": data.absolute.median(),
                "mouth_signed_ms": data.signed.median(),
                "better_than_control": int((data.absolute < control.absolute).sum()),
                "worse_than_control": int((data.absolute > control.absolute).sum()),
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
                "no_closure": int(data.no_closure.sum()),
                "closure_ms": data.closure_ms.median()
                if data.closure_ms.notna().any()
                else None,
                "range_vs": str(control.method.iloc[0]),
                "head": data["head"].median(),
                "shoulder": data.shoulder.median(),
                "background": data.background.median(),
            }
        )
    return pd.DataFrame(summary)


def windows(root, runs):
    return window_summary(*window_trials(root, runs))


def content_window(row, source):
    """Manual word landmarks. Withhold estimates if playout broke continuity."""
    if (
        row["cut_ms"] is not None
        or not row["exact"]
        or row["errors"]
        or row["inserted_ms"]
        or row["overlap_ms"]
        or row["sent_sha"] != row["input_sha"]
    ):
        return None
    if row["name"] == "answer" and source.get("pcm") == (
        "dde1bf7bc953ccf0f623f52f82b417f717c7c9d5088518668c3ce7cd564d7f69"
    ):
        # Bracketed "sunlight" after "Sure, at sunset" on the decoded VM
        # replays. Add one 20 ms threshold bin to the 1040–1120 ms interval.
        return [row["delay_ms"] + 1020, row["delay_ms"] + 1140]
    return row.get("answer_ms")


def transport(r):
    """Charge video through the last sent speech packet, excluding idle padding."""
    if "video_bytes" not in r:
        return {}
    sizes = r["video_bytes"]
    packets = r["packets"]
    if len(sizes) != len(packets) or any(n <= 0 for n in sizes):
        raise ValueError("Unmatched video size ledger")
    stop = max(i + 1 for i, p in enumerate(packets) if p[2])
    return {
        "video_bytes": sum(sizes[:stop]),
        "video_frames": sum(p[1] for p in packets[:stop]),
        "poll_ms": r["max_poll_interval_ms"],
        "gc_ms": r["max_collection_ms"],
    }


def playback_trials(root, runs):
    entries = []
    for run in runs:
        records = rows(root / run, "playback.jsonl", "turns")
        protocol = json.loads((root / run / "protocol.json").read_text())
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
            bounds = content_window(r, protocol["traces"][r["name"]]) or (None, None)
            entries.append(
                {
                    "case": r["name"],
                    "phase": r["phase"],
                    "mode": r["mode"],
                    "input_sha": r["input_sha"],
                    "marker": r["marker_ms"],
                    "first_tick": next(
                        (p[0] for p in r.get("packets", ()) if p[2]), None
                    ),
                    "after_voice": r["delay_ms"] - r["voice_ms"],
                    "after_render": r["delivery_ms"] + r["play_ms"],
                    "insets": sum(
                        e.get("prefix_ticks", 0) > 0 for e in r.get("events", [])
                    ),
                    "retired": sum(
                        e.get("ticks", 0)
                        for e in r.get("events", [])
                        if e["event"] == "replaced"
                    ),
                    "delay": r["delay_ms"],
                    "dispatch": r.get("dispatch_ms", np.nan),
                    "prepared": r["stats"].get("standby_started", 0),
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
                    **transport(r),
                    **(r["stages"] or {}),
                }
            )
    return pd.DataFrame(entries)


def playback_summary(data, control="two", *, archived=False):
    key = ["case", "phase"]
    if (
        data.duplicated([*key, "mode"]).any()
        or any(
            panel.groupby("phase").size().min() != panel["mode"].nunique()
            for _, panel in data.groupby("case")
        )
        or (
            not archived
            and (
                data.input_sha.isna().any()
                or data.groupby(key).input_sha.nunique().max() != 1
            )
        )
        or data.groupby(key).marker.nunique().max() != 1
    ):
        raise ValueError("Incomplete, duplicate or mismatched input pairs")
    base = data[data["mode"] == control].set_index(key)
    if len(base) != data.groupby(key).ngroups:
        raise ValueError(f"Missing {control} control")
    summary = []
    for (name, mode), group in data.groupby(["case", "mode"]):
        g = group.set_index(key)
        diff = base.loc[g.index].delay - g.delay
        summary.append(
            {
                "source": name,
                "mode": mode,
                "n": len(g),
                "control": control,
                "p50_ms": g.delay.median(),
                "p95_ms": g.delay.quantile(0.95) if len(g) >= 20 else None,
                "answer_low": g.answer_low.median()
                if g.answer_low.notna().all()
                else None,
                "answer_high": g.answer_high.median()
                if g.answer_high.notna().all()
                else None,
                "delta_med": diff.median(),
                "after_voice": g.after_voice.median(),
                "after_render": g.after_render.median(),
                "first_half": (
                    (g.first_tick - 25)
                    .mod(32)
                    .isin([0, 8, 24] if mode == "shiftD" else [0])
                ).sum()
                if g.first_tick.notna().all()
                else None,
                "listen_prefix": g.insets.sum(),
                "retired_frames": g.retired.sum(),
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
                "standby_started": g.prepared.sum(),
                "gpu_owner_ms": g.dispatch.median()
                if g.dispatch.notna().all()
                else None,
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


def after_cut(r):
    """Partition the wait from the real cut to the first listening packet.

    Subtract on the playout clock. A packet can already be playing, still
    waiting to start, or absent because publishing has fallen behind.
    """
    if r["idle_ms"] is None or not r.get("packets"):
        return {}
    cut = round(24 * (r["marker_ms"] + r["delay_ms"] + r["cut_ms"] + r["cut_error_ms"]))
    stop = cut + round(r["idle_ms"] * 24)
    active = later = 0
    for _, frames, speech, start, *_ in r["packets"]:
        if not speech or start >= stop:
            continue
        left = min(stop, start + frames * 960) - max(start, cut)
        if left <= 0:
            continue
        if start <= cut:
            active += left
        else:
            later += left
    held = stop - cut - active - later
    if held < 0 or held / 24 > r["gaps_ms"] + 0.05:
        raise ValueError("Inconsistent interruption timeline")
    return {
        "playing_ms": active / 24,
        "later_video_ms": later / 24,
        "hold_ms": held / 24,
    }


def cut_trials(root, runs):
    entries = []
    sources = {}
    for run in runs:
        records = rows(root / run, "playback.jsonl", "turns")
        check_design(
            root / run,
            records,
            {"traces": "name", "methods": "mode", "phases": "phase"},
        )
        protocol = json.loads((root / run / "protocol.json").read_text())
        for name, definition in protocol["traces"].items():
            if sources.setdefault(name, definition) != definition:
                raise ValueError("Mismatched cancellation sources")
        for r in records:
            if r["cut_ms"] is None:
                raise ValueError("Expected a cancellation replay")
            if protocol.get("cut_ms"):
                cuts_list = protocol["cut_ms"]
                expected_cut = cuts_list[
                    protocol["phases"].index(r["phase"]) % len(cuts_list)
                ]
                if r["cut_ms"] != expected_cut:
                    raise ValueError("Cancellation time differs from protocol")
            entries.append(
                {
                    "case": r["name"],
                    "phase": r["phase"],
                    "method": r["mode"],
                    "cut": r["cut_ms"],
                    "marker": r["marker_ms"],
                    "cut_error": abs(r["cut_error_ms"]),
                    "collection_at_cut": r.get("collection_at_cut_ms", np.nan),
                    **transport(r),
                    "mute": r["mute_dispatch_ms"],
                    "sound_after_mute": int(r["residual_peak"] > 0),
                    "late_speech_packets": r["errors"].count("stale"),
                    "sent_prefix_error": int(
                        not r["exact"] or "response offset" in r["errors"]
                    ),
                    "old_motion": r["stale_video_ms"],
                    "gap": r["gaps_ms"],
                    "idle": r["idle_ms"],
                    "aborts": r["stats"].get("aborted", 0),
                    "prepared": r["stats"].get("standby_started", 0),
                    "used": r["stats"].get("standby_used", 0),
                    **after_cut(r),
                }
            )
    return pd.DataFrame(entries)


def cut_summary(data):
    keys = ["case", "phase", "cut"]
    if (
        data.duplicated([*keys, "method"]).any()
        or data.groupby(keys).size().min() != data.method.nunique()
        or data.groupby(keys).marker.nunique().max() != 1
    ):
        raise ValueError("Unpaired or duplicate cut trials")
    summary = []
    for (case, method), g in data.groupby(["case", "method"]):
        breakdown = {}
        fields = ["playing_ms", "later_video_ms", "hold_ms"]
        if set(fields).issubset(g) and not g[fields].isna().any().any():
            if (g[fields].sum(axis=1) - g.idle).abs().gt(0.05).any():
                raise ValueError("Cut stages do not sum to time back to listening")
            breakdown = {
                "playing_mean": g.playing_ms.mean(),
                "later_video_mean": g.later_video_ms.mean(),
                "with_later_video": (g.later_video_ms > 0).sum(),
                "hold_mean": g.hold_ms.mean(),
                "idle_mean": g.idle.mean(),
            }
        summary.append(
            {
                "case": case,
                "method": method,
                "n": len(g),
                "aborted": g.aborts.sum(),
                "standby_started": g.prepared.sum(),
                "standby_used": g.used.sum(),
                "max_cut_error": g.cut_error.max(),
                "max_mute_ms": g.mute.max(),
                "sound_after_mute": g.sound_after_mute.sum(),
                "late_speech_packets": g.late_speech_packets.sum(),
                "sent_prefix_errors": g.sent_prefix_error.sum(),
                "old_video_p50": g.old_motion.median(),
                "old_video_max": g.old_motion.max(),
                "gap_p50": g.gap.median(),
                "gap_max": g.gap.max(),
                "stalls": sum(g.gap > 0.05),
                "no_idle": g.idle.isna().sum(),
                "idle_p50": g.idle.median(),
                "idle_max": g.idle.max(),
                **breakdown,
            }
        )
    return pd.DataFrame(summary)


def playback(root, runs):
    return playback_summary(playback_trials(root, runs))


def cuts(root, runs):
    return cut_summary(cut_trials(root, runs))


def standby(root, runs):
    """Check whether preparing idle changed the bitstream sent to the player."""

    def interval(r):
        # Include the first return to idle on a cut. Ignore trailing filler.
        n = (
            max(i for i, p in enumerate(r["packets"]) if p[2])
            + 1
            + int(r["cut_ms"] is not None)
        )
        if len(r["packets"]) != len(r["video_digests"]) or len(r["packets"]) < n:
            raise ValueError("Missing standby video evidence")
        return [p[:3] for p in r["packets"][:n]], r["video_digests"][:n]

    matched = []
    for job in runs:
        folder = root / job
        trials = rows(folder, "playback.jsonl", "turns")
        check_design(
            folder, trials, {"traces": "name", "methods": "mode", "phases": "phase"}
        )
        lookup = {(r["mode"], r["name"], r["phase"]): r for r in trials}
        modes = {r["mode"] for r in trials}
        if "guarded7" in modes:
            protocol = json.loads((folder / "protocol.json").read_text())
            if protocol.get("guarded7_reserve_ms") != 120:
                raise ValueError("Unverified speech continuation reserve")
        if (
            "stream7" not in modes
            or not modes - {"stream7"}
            or modes - {"standby7", "stream7", "guarded7"}
        ):
            raise ValueError("Expected a paired standby study")
        for other in trials:
            if other["mode"] == "stream7":
                continue
            primary = lookup["stream7", other["name"], other["phase"]]
            if any(primary[k] != other[k] for k in ("marker_ms", "cut_ms")):
                raise ValueError("Mismatched standby replay")
            a, va = interval(primary)
            b, vb = interval(other)
            matched.append(
                {
                    "job": job,
                    "recording": primary["name"],
                    "variant": other["mode"],
                    "n": 1,
                    "same_plan": int(a == b),
                    "identical_video": int(a == b and va == vb),
                    "same_pcm": int(primary["sent_sha"] == other["sent_sha"]),
                    "started": other["stats"].get("standby_started", 0),
                    "used": other["stats"].get("standby_used", 0),
                    "dispatch_ms_change": other["dispatch_ms"] - primary["dispatch_ms"],
                    "holds_avoided": int(primary["gaps_ms"] > 0.05)
                    - int(other["gaps_ms"] > 0.05),
                }
            )
    grouped = pd.DataFrame(matched).groupby(["job", "recording", "variant"])
    return (
        grouped.sum()
        .assign(dispatch_ms_change=grouped.dispatch_ms_change.mean())
        .reset_index()
    )


def main():
    from .cache_report import costs

    parser = argparse.ArgumentParser()
    reports = {
        "windows": windows,
        "playback": playback,
        "cuts": cuts,
        "cache": costs,
        "standby": standby,
    }
    parser.add_argument("kind", choices=reports)
    parser.add_argument("root", type=Path)
    parser.add_argument("jobs", nargs="+")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--control", default="two", help="Control for playback delay only"
    )
    args = parser.parse_args()
    if args.kind == "playback":
        table = playback_summary(playback_trials(args.root, args.jobs), args.control)
    else:
        table = reports[args.kind](args.root, args.jobs)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if args.out:
        table.to_csv(args.out, index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
