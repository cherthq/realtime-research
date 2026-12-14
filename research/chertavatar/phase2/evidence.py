"""Build or verify the numeric Phase 2 handoff. Never copy PCM, URLs or media."""

import argparse
import json
from pathlib import Path

import pandas as pd

from . import analyze as a
from .cache_report import costs
from .recovery import TRIALS
from .schedules import schedules
from .sound import check as check_audio

HERE = Path(__file__).resolve().parents[1] / "evidence" / "phase2"
STAGES = ["voice", "context", "slot", "render", "overhead", "hold", "queue", "leading"]
REPLIES = {
    "main": (["math32", "answer20", "mixed4"], "two"),
    "joined": (["joined8"], "temporary"),
    "continuous": (["uncut4"], "stream7"),
    "delivery": (["guard4"], "stream7"),
    "codec": (["paired4"], "stream7"),
}
CUTS = {
    "cancel": ["cuts16"],
    "preparation": ["standby16"],
    "repeat": ["confirm16"],
    "codec": ["splice8"],
}
RENDERS = {"length": ["control", "window"], "matched": ["matched", "cue32"]}


def save_numbers(frame, path):
    # Only these categorical fields are safe to share. Refuse accidental new
    # string columns (for example a path, transcript, raw hash or address).
    labels = {
        "panel",
        "case",
        "mode",
        "method",
        "key",
        "experiment",
        "variant",
        "job",
        "recording",
        "name",
        "challenge",
    }
    for key in frame.select_dtypes(exclude=["number", "bool"]):
        if (
            key not in labels
            or frame[key].isna().any()
            or not frame[key]
            .astype("string")
            .str.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_+-]{0,23}")
            .all()
        ):
            raise ValueError(f"Unexpected string column {key}")
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.9g")


def movie_results(folder):
    """Keep the requested phase, including the cases with playback holds."""
    observed = a.rows(folder / "movies", "movies.jsonl", "clips")
    observed += a.rows(folder / "paired-sc", "movies.jsonl", "clips")
    records = pd.DataFrame(observed)
    key = ["job", "name", "method", "phase"]
    expected = set()
    seen = {}
    for group in [*(v[0] for v in REPLIES.values()), *CUTS.values()]:
        for job in group:
            config = json.loads((folder / job / "protocol.json").read_text())
            for name, source in config["traces"].items():
                if seen.setdefault(name, source) != source:
                    raise ValueError(f"Different provider capture for {name}")
                if job in {"confirm16", "guard4"}:
                    continue  # Numeric repeat without rendering the MP4s.
                expected.update(
                    (job, name, method, config["phases"][0])
                    for method in config["methods"]
                )
    if (
        records.duplicated(key).any()
        or set(records[key].itertuples(index=False, name=None)) != expected
    ):
        raise ValueError("Incomplete movie comparison")
    return records


def recovery_summary(frame):
    indexes = ["trial", "mode", "cut_ms", "rest_ms", "reply_ms"]
    expected = {
        (i, m, *config)
        for i, config in enumerate(TRIALS)
        for m in ("stream7", "standby7")
    }
    if (
        frame.duplicated(indexes).any()
        or set(frame[indexes].itertuples(index=False, name=None)) != expected
    ):
        raise ValueError("Incomplete recovery comparison")
    if (frame.new_heard_samples != frame.reply_ms * 24).any():
        raise ValueError("Incomplete follow-up audio")
    return (
        frame.groupby("mode")
        .agg(
            pairs=("trial", "size"),
            followup_median_ms=("followup_ms", "median"),
            max_cut_error_ms=("cut_error_ms", lambda values: values.abs().max()),
            max_speech_gap_ms=("in_speech_gap_ms", "max"),
            stalls=("media_gap_ms", lambda values: (values > 0.05).sum()),
            max_gap_ms=("media_gap_ms", "max"),
            snapshots=("max_snapshots", "max"),
            peak_mib=("peak_mib", "max"),
            released_mib=("released_mib", "max"),
        )
        .reset_index()
    )


def codec_summary(frame, matched):
    """Compare packet layouts at the exact same crop, tick and model state."""
    keys = ["key", "shift", "method", "stress"]
    fields = ["short_bytes", "native_bytes", "single_bytes"]
    clips = matched[matched.method.isin(["two", "16+7"])]
    if (
        frame.duplicated([*keys, "tick"]).any()
        or set(frame[keys].itertuples(index=False, name=None))
        != set(clips[keys].itertuples(index=False, name=None))
        or frame.groupby(["key", "shift", "tick"]).size().ne(2).any()
        or (frame.tick % 16).any()
        or frame.isna().any().any()
        or (frame[fields] <= 0).any().any()
        or frame.groupby(keys)[fields].nunique().ne(1).any().any()
    ):
        raise ValueError("Incomplete codec controls")
    data = frame.assign(midpoint=frame.tick % 32 == 16)
    return (
        data.groupby(["method", "midpoint"])
        .agg(
            edges=("tick", "size"),
            raw=("raw", "median"),
            short=("short", "median"),
            native=("native", "median"),
            single=("single", "median"),
            raw_ratio=("raw_ratio", "median"),
            short_ratio=("short_ratio", "median"),
            native_ratio=("native_ratio", "median"),
            single_ratio=("single_ratio", "median"),
        )
        .reset_index()
    )


def clock_summary(frame):
    """Account for time charged before the deadline as well as late dispatch."""
    modes = {"normal", "young", "full", "before"}
    pairs = {(i, m) for i in range(8) for m in modes}
    if (
        frame.duplicated(["trial", "mode"]).any()
        or set(zip(frame.trial, frame["mode"])) != pairs
        or frame.isna().any().any()
        or (frame.collection_ms < 0).any()
        or (
            frame.collection_ms.where(frame["mode"] == "before", 0) != frame.before_ms
        ).any()
        or ((frame.collection_ms == 0) != (frame["mode"] == "normal")).any()
    ):
        raise ValueError("Incomplete clock controls")
    return (
        frame.groupby("mode")
        .agg(
            attempts=("trial", "size"),
            median_late_ms=("cut_late_ms", "median"),
            max_late_ms=("cut_late_ms", "max"),
            median_collection_ms=("collection_ms", "median"),
            median_before_ms=("before_ms", "median"),
        )
        .reset_index()
    )


def transport_summary(replies, cuts):
    """Compare byte counts only when the two players sent the same duration."""
    measurements = []
    for kind, d in (
        ("reply", replies),
        ("cut", cuts.rename(columns={"method": "mode"})),
    ):
        for name, g in d[d.panel == "codec"].groupby("case"):
            sizes = g.pivot(index="phase", columns="mode", values="video_bytes")
            if sizes.isna().any().any() or set(sizes) != {"stream7", "paired7"}:
                raise ValueError("Missing paired video sizes")
            durations = g.pivot(index="phase", columns="mode", values="video_frames")
            match = durations.stream7 == durations.paired7
            usable = sizes.loc[match]
            measurements.append(
                {
                    "kind": kind,
                    "case": name,
                    "pairs": len(sizes),
                    "matched": len(usable),
                    "stream_bytes": usable.stream7.sum(),
                    "paired_bytes": usable.paired7.sum(),
                    "saved_pct": 100 * (1 - usable.paired7.sum() / usable.stream7.sum())
                    if len(usable)
                    else None,
                    "max_poll_ms": g.poll_ms.max(),
                    "max_gc_ms": g.gc_ms.max(),
                }
            )
    return pd.DataFrame(measurements)


def queue_summary(replies):
    """Isolate the effect of replacing idle media on the same short renderer."""
    panel = replies[replies["mode"].isin(["two", "queue7", "stream7"])]
    records = []
    for (name, case), group in panel.groupby(["panel", "case"]):
        if "queue7" not in set(group["mode"]):
            continue
        paired = group.pivot(index="phase", columns="mode", values="delay")
        if set(paired) != {"two", "queue7", "stream7"} or paired.isna().any().any():
            raise ValueError("Missing control for the idle replacement comparison")
        ticks = group[group["mode"] == "stream7"].set_index("phase").retired
        shorter = paired.two - paired.queue7
        replace = paired.queue7 - paired.stream7
        records.append(
            {
                "panel": name,
                "case": case,
                "starts": len(paired),
                "shorter_wins": (shorter > 1).sum(),
                "shorter_mean_ms": shorter.mean(),
                "replacement_wins": (replace > 1).sum(),
                "replacement_losses": (replace < -1).sum(),
                "replacement_mean_ms": replace.mean(),
                "saved_matches_removed": ((replace - ticks * 40).abs() <= 1).sum(),
                "total_mean_ms": (paired.two - paired.stream7).mean(),
            }
        )
    return pd.DataFrame(records)


def export(private, dest, scans=None):
    dest.mkdir(parents=True, exist_ok=True)
    timing = []
    interruptions = []
    for panel, (jobs, control) in REPLIES.items():
        trial = a.playback_trials(private, jobs)
        a.playback_summary(
            trial, control
        )  # Validate the actual input hashes before removing them.
        if trial.groupby("case").input_sha.nunique().max() != 1:
            raise ValueError("Waveform changed with start position")
        timing.append(trial.drop(columns="input_sha").assign(panel=panel))
    for panel, jobs in CUTS.items():
        trial = a.cut_trials(private, jobs)
        a.cut_summary(trial)
        interruptions.append(trial.assign(panel=panel))
    openings, packets = [], []
    for panel, jobs in RENDERS.items():
        clips, passes = a.window_trials(private, jobs)
        a.window_summary(clips, passes)
        openings.append(clips.assign(panel=panel))
        packets.append(passes.assign(panel=panel))
    tables = {
        "replies": pd.concat(timing),
        "cuts": pd.concat(interruptions),
        "openings": pd.concat(openings),
        "packets": pd.concat(packets),
        "cache": costs(private, ["proof", "cache1", "prefill1"]),
        "standby": a.standby(private, ["standby16", "confirm16", "uncut4", "guard4"]),
        "recovery": pd.DataFrame(
            a.rows(private / "recovery", "recovery.jsonl", "trials")
        ),
        "movies": movie_results(private),
        "clock": pd.DataFrame(a.rows(private / "clock", "clock.jsonl", "attempts")),
        "codec": pd.DataFrame(a.rows(private / "codec", "codec.jsonl", "boundaries")),
    }
    recovery_summary(tables["recovery"])
    clock_summary(tables["clock"])
    codec_summary(tables["codec"], tables["openings"].query('panel == "matched"'))
    tables["sound"] = pd.DataFrame(check_audio(private, tables["movies"]))
    if scans:
        tables["schedules"] = schedules(scans)
    for name, frame in tables.items():
        save_numbers(frame, dest / (name + ".csv"))


def combine(panels):
    # Small panels omit p95 altogether. Infer optional column types after
    # pooling the summaries to avoid coercing missing values to strings.
    return pd.DataFrame([r for d in panels for r in d.to_dict("records")])


def summary(root):
    data = pd.read_csv(root / "replies.csv")
    if data.duplicated(["panel", "case", "mode", "phase"]).any():
        raise ValueError("Duplicate observations")
    if set(data.panel) != set(REPLIES):
        raise ValueError("Missing reply panel")
    good = data.partitioned == 1
    if (
        data.loc[good, STAGES].isna().any().any()
        or (data.loc[good, STAGES].sum(axis=1) - data.loc[good, "delay"])
        .abs()
        .gt(0.1)
        .any()
    ):
        raise ValueError("Stages do not sum to measured latency")
    # Each case stands for a single verified input. The CSV has no content hashes.
    replies = combine(
        a.playback_summary(d, REPLIES[panel][1], archived=True).assign(panel=panel)
        for panel, d in data.groupby("panel")
    )
    cuts = pd.read_csv(root / "cuts.csv")
    if set(cuts.panel) != set(CUTS):
        raise ValueError("Missing cancellation panel")
    interrupted = combine(
        a.cut_summary(d).assign(panel=panel) for panel, d in cuts.groupby("panel")
    )
    movies = pd.read_csv(root / "movies.csv")
    movies["peak_onset_error_ms"] = movies.onset_error_ms.abs()
    clips = pd.read_csv(root / "openings.csv")
    packets = pd.read_csv(root / "packets.csv")
    if set(packets.panel) != set(RENDERS) or set(clips.panel) != set(RENDERS):
        raise ValueError("Missing window comparison")
    renderer = combine(
        a.window_summary(
            clips[clips.panel == panel], packets[packets.panel == panel]
        ).assign(panel=panel)
        for panel in RENDERS
    )
    profile = packets[(packets.panel == "matched") & (packets.method == "16+7")]
    result = {
        "replies": replies,
        "queue": queue_summary(data),
        "stages": data.loc[good]
        .groupby(["panel", "case", "mode"])[[*STAGES, "delay"]]
        .mean()
        .reset_index(),
        "interruptions": interrupted,
        "renderer": renderer,
        "halves": profile.groupby((profile.tick % 32).rename("offset"))
        .agg(
            n=("ms", "size"),
            render_p50=("ms", "median"),
            render_p95=("ms", lambda ms: ms.quantile(0.95)),
            render_max=("ms", "max"),
            denoise_p50=("denoise", "median"),
            decode_p50=("decode", "median"),
        )
        .reset_index(),
        "cache": pd.read_csv(root / "cache.csv"),
        "standby": pd.read_csv(root / "standby.csv"),
        "codec": codec_summary(
            pd.read_csv(root / "codec.csv"), clips[clips.panel == "matched"]
        ),
        "transport": transport_summary(data, cuts),
        "clock": clock_summary(pd.read_csv(root / "clock.csv")),
        "sound": pd.read_csv(root / "sound.csv")
        .groupby("job")
        .agg(
            compared_ticks=("active", "sum"),
            silent_mismatch=("silent_mismatch", "sum"),
            below_095=("below_095", "sum"),
            worst_similarity=("worst", "min"),
            active_after_cut=("post_mute_active", "sum"),
            after_100_peak=("after_100_peak", "max"),
        )
        .reset_index(),
        "recovery": recovery_summary(pd.read_csv(root / "recovery.csv")),
        "movies": movies.groupby("job")
        .agg(
            clips=("name", "size"),
            frames=("frames", "sum"),
            missing=("missing", "sum"),
            peak_frame_ms=("max_frame_ms", "max"),
            stamp_error_ms=("stamp_error_ms", "max"),
            onset_error_ms=("peak_onset_error_ms", "max"),
            idle_boundaries=("idle_boundary_count", "sum"),
            entry_vs_idle_median=("entry_vs_idle", "median"),
            idle_ratio_median=("idle_ratio", "median"),
            entry_ratio_median=("entry_ratio", "median"),
            max_entry_ratio=("entry_ratio", "max"),
            max_return_ratio=("return_ratio", "max"),
        )
        .reset_index(),
    }
    if (root / "schedules.csv").is_file():
        virtual = pd.read_csv(root / "schedules.csv")
        result["simulations"] = (
            virtual.groupby("experiment")[["n", "underruns", "late"]]
            .sum()
            .reset_index()
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-private",
        type=Path,
        help="Rebuild from completed jobs with their study names",
    )
    parser.add_argument("--evidence", type=Path, default=HERE)
    parser.add_argument(
        "--scans", type=Path, help="Directory of optional CPU simulation logs"
    )
    args = parser.parse_args()
    if args.scans and not args.from_private:
        parser.error("Use python -m phase2.schedules to check simulations alone")
    if args.from_private:
        if args.evidence.resolve() == HERE.resolve():
            parser.error(
                "Specify a fresh --evidence path to avoid replacing the frozen run"
            )
        export(args.from_private, args.evidence, args.scans)
    for name, frame in summary(args.evidence).items():
        print(name)
        print(
            frame.to_string(index=False, na_rep="—", float_format=lambda x: f"{x:.2f}")
        )


if __name__ == "__main__":
    main()
