"""Build or inspect a numeric-only record of the matched H100 experiments."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase2 import analyze
from phase2.evidence import save_numbers

from . import (
    axis_metrics,
    grid,
    iqa_report,
    long_clock,
    panels,
    quiet_metrics,
    report,
    speech_report,
)
from .records.common import SUBJECTS, cohort, finished, pairing
from .records.compute import (
    GUARDS,
    cache_counts,
    channel_counts,
    encoder_test,
    inactive_counts,
    integrated_tables,
    joined_cache,
    kernel_table,
    pixel_checks,
    projection_repeat,
    quarter_windows,
    screening,
    selected_cache,
    sink_cost,
    verify_channels,
    verify_inactive,
    verify_integrated,
    verify_schedule,
    verify_sink,
)
from .records.decoder import (
    DECODER_SERIES,
    calibration_checks,
    confirm_grid,
    continuity,
    decode,
    startup_fits,
)
from .records.detail import (
    DIRECTION_RUNS,
    display,
    scale,
    sequence_probe,
    surface_test,
    surface_validation,
    verify_direction,
    verify_sequence,
    verify_surface,
)
from .records.picture import (
    FEEDBACK,
    appearance,
    coded_color,
    color_scores,
    endurance,
    feature_scores,
    iris_trials,
    local_exposure,
    repeat_reference,
    value_control,
    verify_coded_color,
    verify_color,
    verify_feedback,
    verify_flow,
    verify_reference_comparison,
)
from .records.playout import (
    cadence,
    check_joins,
    delivery,
    join_events,
    leads,
    overlap_budget,
    playback,
    response_table,
    scheduling,
    verify_codec,
    verify_replays,
    verify_video_grid,
)
from .records.speech import (
    articulation,
    before_after_clock,
    check_media_clock,
    lip_transfer,
    quiet_gates,
    studies,
    verify_angles,
    verify_clock_pairs,
    verify_gates,
    verify_lip_cues,
)

HERE = report.HERE


SCOPE = ("native", "checkpoint", "exact", "match", "band", "balance")


def export(root, dest):
    finished(root, "final", thermal=True)
    report.export(root, "final", dest)
    report.read(dest)
    finished(root, "stack", thermal=True)
    report.export(root, "stack", dest / "stack", control="exact")
    report.read(dest / "stack")
    finished(root, "repeat", thermal=True)
    report.export(root, "repeat", dest / "repeat")
    report.replication(dest / "repeat")
    panels.tabulate(
        root,
        dest,
        speed=(
            "rapid",
            "rapid2",
            "rapid3",
            "rapid4",
            "switch",
            "swap",
            "affine",
            "scratch",
            "pixels",
        ),
        rolls=(
            "rollscreen",
            "cue",
            "tone",
            "confirm",
            "face",
            "track",
            "field",
            "polish",
            "marathon",
            "longface",
            "anchor",
            "readv",
            "prior",
            "feedback",
            "linked",
            "highcast",
        ),
    )
    finished(root, "confirm", thermal=True)
    for job in ("rapid4", "switch", "swap", "affine", "scratch", "pixels"):
        finished(root, job, thermal=True)
    cues = pd.DataFrame(analyze.rows(root / "switch", "cues.jsonl"))
    if (
        len(cues) != 4
        or set(cues.method) != {"dynamic", "staged"}
        or not cues.eager.eq(0).all()
        or not cues.replays.gt(0).all()
        or not (cues.method.eq("staged") == cues.cue_switches.ge(2)).all()
    ):
        raise ValueError("Incomplete transition controls")
    swaps = pd.DataFrame(analyze.rows(root / "swap", "cues.jsonl"))
    cohort(swaps, method=["staged", "swap"], rep=[0, 1])
    if not (
        swaps.eager.eq(0).all()
        and swaps.cue_switches.ge(2).all()
        and swaps.groupby("rep").cue_switches.nunique().eq(1).all()
        and swaps.groupby("rep").replays.nunique().eq(1).all()
        and swaps.text_bytes.eq(
            swaps.method.map({"swap": 3, "staged": 4}) * (9 * 2**28)
        ).all()
    ):
        raise ValueError("Incomplete bank exchange or wrong active bytes")
    same = pd.concat(
        [
            panels.exact_match(
                root,
                "matrix",
                "final",
                {k: k for k in ("checkpoint", "match", "native")},
            ),
            panels.exact_match(root, "sweep", "final", {"band": "band"}),
            panels.exact_match(
                root, "final", "stack", {k: k for k in ("native", "exact", "balance")}
            ),
            panels.exact_match(root, "panel", "align", {"align0": "balance"}),
            panels.exact_match(root, "offset", "checkhold", {"hold0": "align0"}),
            panels.exact_match(root, "align", "lips", {"lip0": "align0"}),
            panels.exact_match(root, "lead", "calm", {"listen7": "listen7"}),
            panels.exact_match(
                root, "final", "panel", {k: k for k in ("native", "match", "balance")}
            ),
            panels.exact_match(
                root, "wide3", "wide4", {"native": "native", "match": "match"}
            ),
            panels.exact_match(
                root, "wide4", "wide5", {k: k for k in ("native", "match", "trimmed")}
            ),
        ]
    )
    codec, bytes_table = delivery(root)
    displays = [display(root, job) for job in ("panel", "refine", "texture")]
    tables = {
        **screening(root),
        **axis_metrics.calibrate(root, cohort),
        "color_feedback": axis_metrics.feedback(root, cohort),
        "combined_feedback": axis_metrics.feedback(root, cohort, combined=True),
        "audio_encoder": encoder_test(root),
        **sink_cost(root),
        "layout": pd.DataFrame(
            analyze.rows(root / "layout", "layout.jsonl", "panels")
        ).rename(columns={"anchor": "method"}),
        **quiet_metrics.analyze(root),
        **quiet_metrics.analyze(root, "view", "longface", quiet_metrics.DISPLAY),
        **quiet_metrics.analyze(root, "listener", "longface", quiet_metrics.TRACKING),
        **quiet_metrics.analyze(root, "listener2", "marathon", quiet_metrics.TRACKING),
        **quiet_metrics.analyze(root, "watch", "longface", quiet_metrics.WATCH),
        **quiet_metrics.analyze(root, "watch2", "marathon", quiet_metrics.WATCH),
        **quiet_metrics.analyze(root, "depth", "longface", quiet_metrics.DEPTH),
        **quiet_metrics.analyze(root, "depth2", "marathon", quiet_metrics.DEPTH),
        "pixel_calls": pd.DataFrame(
            [
                pixel_checks(root, n)
                for n in (
                    "pixels",
                    "wide5",
                    "wide6",
                    "ceiling",
                    "stack",
                    "repeat",
                    "quarterfast",
                )
            ]
        ),
        **quarter_windows(root),
        **quarter_windows(root, fast=True),
        **quarter_windows(root, fill=True),
        **long_clock.tables(root),
        **grid.acceleration(root),
        **grid.wire(root),
        **grid.output_rate(root),
        **grid.display_path(root),
        **{
            "packed_" + k: v for k, v in playback(root, ("pack",), ("packcut",)).items()
        },
        "isolated_packets": grid.compare_packets(
            root, ("isolate", "source7"), ("isolate", "exact7")
        ),
        **{
            "isolated_" + k: v
            for k, v in playback(root, ("isolate",), ("isolatecut",)).items()
        },
        "join_stats": join_events(root),
        **{
            "stitched_" + k: v
            for k, v in playback(root, ("stitch",), ("stitchcut",)).items()
        },
        "projection_repeat": projection_repeat(root),
        "selected_cache": selected_cache(root),
        "joined_cache": joined_cache(root),
        "av_rows": joined_cache(root, "avtest"),
        "schedule_cache": joined_cache(root, "cachets"),
        "schedule_checks": cache_counts(root),
        "channel_checks": channel_counts(root),
        "channel_cache": joined_cache(root, "chan"),
        "inactive_checks": inactive_counts(root),
        "inactive_time": joined_cache(root, "inactive"),
        "sequence_probe": sequence_probe(root),
        **appearance(root),
        **local_exposure(root),
        **{"field_" + k: v for k, v in local_exposure(root, "field").items()},
        **{"polish_" + k: v for k, v in local_exposure(root, "polish").items()},
        "repeat_reference": repeat_reference(root),
        "chroma": color_scores(root),
        "cast": coded_color(root),
        **value_control(root),
        **value_control(root, "prior"),
        **value_control(root, "feedback"),
        **value_control(root, "linked"),
        "appearance": pd.concat(
            [
                feature_scores(root, job)
                for job in (
                    "face",
                    "track",
                    "field",
                    "polish",
                    "anchor",
                    "readv",
                    "prior",
                    "feedback",
                    "linked",
                    "highcast",
                    "marathon",
                    "longface",
                    "rest",
                    "view",
                    "listener",
                    "listener2",
                    "watch",
                    "watch2",
                    "depth",
                    "depth2",
                )
            ]
        ),
        **{"track_" + k: v for k, v in local_exposure(root, "track").items()},
        "endurance": pd.concat([endurance(root, j) for j in ("marathon", "longface")]),
        **scale(root),
        **grid.resolution(root),
        **{k: pd.concat([d[k] for d in displays]) for k in displays[0]},
        **playback(root),
        **{"cue_" + k: v for k, v in playback(root, ("talk",), ("talkcut",)).items()},
        **{
            "recent_" + k: v
            for k, v in playback(root, ("recent",), ("recentcut",)).items()
        },
        "reference": pd.concat([continuity(root, j) for j in DECODER_SERIES]),
        "overlap_fit": startup_fits(root),
        "calibration": calibration_checks(root),
        "motion": pd.concat(
            [
                pd.DataFrame(analyze.rows(root / j, "flow.jsonl", "rows"))
                for j in ("face-flow", "track-flow", "field-flow", "polish-flow")
            ]
        ),
        "switch": cues,
        "swaps": swaps,
        "delivery": codec,
        "cadence": cadence(root),
        "bytes": bytes_table,
        "repeat": same,
        "decode": pd.concat([decode(root), decode(root, "halo")]),
        "restart": leads(root),
        "bands": response_table(root),
        "eyes": pd.concat(
            [
                iris_trials(root, j)
                for j in (
                    "face",
                    "track",
                    "field",
                    "polish",
                    "marathon",
                    "longface",
                    "anchor",
                    "readv",
                    "prior",
                    "feedback",
                    "linked",
                    "highcast",
                )
            ]
        ),
        "grid_shape": pd.concat(
            [
                articulation(root, j)
                for j in (
                    "final",
                    "wide4",
                    "wide5",
                    "wide6",
                    "ceiling",
                    "stack",
                    "repeat",
                    "refine",
                    "texture",
                )
            ]
        ),
        "shape": pd.concat(
            [
                articulation(root, j)
                for j in (
                    "align",
                    "offset",
                    "hold",
                    "checkhold",
                    "voicehold",
                    "calm",
                    "lips",
                    "lipcue",
                    "dialog",
                    "recheck",
                    "sinkpair",
                )
            ]
        ),
        "lip_cues": lip_transfer(root),
        **integrated_tables(root),
        "interval_cues": lip_transfer(root, "dialog", "cue0"),
        "joint_cues": lip_transfer(root, "recheck", "joint0"),
        "joint_timing": pd.concat([pairing(root, job) for job in ("bare", "recheck")]),
        "media_clock": pd.DataFrame(
            analyze.rows(root / "refclock", "clock.jsonl", "clocks")
        ),
        "origin_check": before_after_clock(root),
        "technical": iqa_report.table(root),
        **speech_report.table(root, cohort),
        "surface": surface_test(root),
        "surface_holdout": surface_validation(root),
        "contrast": surface_test(root, "draw"),
        "contrast_holdout": surface_validation(root, "drawval"),
        "gates": pd.concat([quiet_gates(root, j) for j in ("checkhold", "voicehold")]),
        **studies(
            root,
            (
                ("align", "align0"),
                ("offset", "align0"),
                ("hold", "hold0"),
                ("checkhold", "hold0"),
                ("voicehold", "hold0"),
                ("calm", "listen7"),
                ("lips", "lip0"),
                ("lipcue", "lip0"),
                ("dialog", "cue0"),
                ("recheck", "joint0"),
                ("sinkpair", "balance"),
            ),
        ),
        "virtual": pd.concat([scheduling(root, c) for c in (False, True)]),
        "overlap": pd.concat(
            [overlap_budget(root, j) for j in ("talk", "recent", "gridlow", "gridhigh")]
        ),
    }
    if any((root / job).exists() for job in ("profilebase", "profilep")):
        tables["profile"] = kernel_table(root)
    for name, df in tables.items():
        save_numbers(df, dest / (name + ".csv"))


def audit(root):
    tables = report.read(root)
    report.replication(root / "repeat")
    stack = report.read(root / "stack")
    if set(stack["render"].index) != {"native", "exact", "balance", "tracked", "joint"}:
        raise ValueError("Incomplete joint speed trial")
    if (root / "profile.csv").is_file():
        events = pd.read_csv(root / "profile.csv")
        cohort(
            events[events.method == "matmul"],
            job=["profilebase", "profilep"],
            tick=[64, 80],
        )
        if not (events.calls.gt(0).all() and events.ms.ge(0).all()):
            raise ValueError("Incomplete activity log")
    speed = tables["render"]
    if set(speed.index) != set(SCOPE):
        raise ValueError("Expected the six-arm paired screen")

    def load(name):
        return pd.read_csv(root / (name + ".csv"))

    for table, methods in (
        ("joined_cache", ("plain", "single")),
        ("av_rows", ("affine", "avrows")),
        ("schedule_cache", ("affine", "schedule")),
        ("channel_cache", ("affine", "channel")),
        ("inactive_time", ("affine", "inactive")),
    ):
        pairs = load(table)
        cohort(pairs, method=methods)
        if not (pairs.blocks.eq(40).all() and pairs.matched.eq(8).all()):
            raise ValueError(f"Incomplete exact render comparison in {table}")
    verify_schedule(load("schedule_checks"))
    verify_integrated(
        load("packed_render_speed"),
        load("packed_render_checks"),
        load("packed_render_cache"),
    )
    verify_channels(load("channel_checks"))
    verify_inactive(load("inactive_checks"))
    verify_sequence(load("sequence_probe"))
    v = load("direction")
    if set(v.job) != set(DIRECTION_RUNS):
        raise ValueError("Incomplete reconstruction comparison")
    for _, group in v.groupby("job"):
        verify_direction(group)
    control = v[
        v.method.isin(["cubic", "mixed", "tempo5", "noise"]) & v.job.ne("steercheck")
    ]
    if (
        control.groupby(["case", "tick", "mode", "method"])[
            ["psnr", "fine", "motion", "edge", "error"]
        ]
        .nunique()
        .ne(1)
        .any()
        .any()
    ):
        raise ValueError("Reconstruction control changed")
    repeated = load("wide_repeat")
    cohort(repeated, method=["native", "balance"])
    if (
        not repeated[["pairs", "full_comparable", "crop_equal", "full_equal"]]
        .eq(8)
        .all()
        .all()
    ):
        raise ValueError("640 replication mismatch")
    wide = load("wide")
    for job, arms, units, blocks in [
        ("wide6", ["native", "balance", "joint"], 4, 158),
        ("ceiling", ["native", "balance", "trimmed"], 1, 44),
    ]:
        df = wide[wide.job == job]
        cohort(df, method=arms)
        angles = load("grid_shape")
        subset = angles[angles.job == job]
        cohort(
            subset,
            method=arms,
            shift=(0, 8, 16, 24),
            key=[
                f"case-{i}-{name}"
                for i in range(1, units + 1)
                for name in ("call07", "call02")
            ],
        )
        if not (
            df.blocks.eq(blocks).all()
            and df.p95.ge(df.p50).all()
            and df.late.between(0, 2 * blocks).all()
            and subset.observed.between(19, 20).all()
        ):
            raise ValueError("Incomplete native resolution check")
    long_clock.verify(load)
    check_media_clock(load("media_clock"))
    verify_clock_pairs(
        load("origin_check"), pd.concat([load("shape"), load("grid_shape")])
    )
    iqa_report.verify(load("technical"))
    speech_report.verify(load("speech_controls"), load("speech_alignment"), cohort)
    verify_surface(load("surface"))
    verify_surface(load("surface_holdout"), validation=True)
    for suffix in ("", "_holdout"):
        paired = load("contrast" + suffix)
        verify_surface(paired, validation=bool(suffix), preserve=True)
        index = ["case", "tick", "method"] if suffix else ["key", "panel", "method"]
        reference = load("surface" + suffix)

        def controls(data, index=index):
            return (
                data[data.method.isin(["stock", "shrink"])]
                .set_index(index)
                .sort_index()
            )

        if not np.allclose(controls(paired), controls(reference), atol=2e-5, rtol=1e-5):
            raise ValueError("Control render changed during edge test")
    verify_lip_cues(load("lip_cues"), load("gates"))
    intervals = load("interval_cues")
    verify_lip_cues(intervals, load("gates"))
    if not (
        intervals.lead.between(0, intervals.idle).all()
        and intervals.idle.le((intervals.onset + intervals.speaking) * 2).all()
        and 0 < intervals.lead.sum() < intervals.idle.sum()
        and intervals.pixels.all()
        and intervals.latent.all()
    ):
        raise ValueError("Control mismatch or insufficient mixed intervals")
    fresh = load("joint_cues")
    cohort(
        fresh,
        key=[f"case-{c}-{p}" for p in ("call02", "call07") for c in range(1, 5)],
        shift=[4, 13, 20, 29],
    )
    if not (
        fresh.lead.between(0, fresh.idle).all()
        and fresh.idle.le((fresh.onset + fresh.speaking) * 2).all()
        and fresh.idle.sum() > 0
        and fresh.pixels.all()
        and fresh.latent.all()
        and fresh.full.all()
    ):
        raise ValueError("Fresh control failed to repeat")
    summary = load("joint_timing")
    cohort(summary, method=["joint", "joint0", "jointCue"])
    if not (
        summary.blocks.nunique() == 1
        and summary.p50.gt(0).all()
        and summary.p95.ge(summary.p50).all()
    ):
        raise ValueError("Mismatched joint timing control")
    fits = load("color_basis")
    eligible = axis_metrics.validate(load("color_response"), fits, cohort)
    axis_metrics.validate_feedback(load("color_feedback"), cohort)
    axis_metrics.validate_feedback(load("combined_feedback"), cohort, combined=True)
    if not eligible or not fits.eligible.eq(eligible).all():
        raise ValueError("Color response check changed")
    replay = {"case": ["math", "answer", "search"], "phase": range(0, 32, 4)}
    cohort(load("accelerated_turns"), mode=["stage", "packed"], **replay)
    cohort(load("accelerated_audio"), name=replay["case"])
    for table in ("accelerated_packets", "isolated_packets"):
        samples = load(table)
        cohort(samples, **replay)
        if not (
            samples.pcm_equal.all()
            and samples.compared.between(1, samples.packets).all()
            and samples.equal.between(0, samples.compared).all()
            and samples.same_watermark.isin([True, False]).all()
            and samples.alt_equal.between(0, samples.alternatives).all()
            and samples.alternatives.between(0, 7).all()
        ):
            raise ValueError(f"Missing playback comparisons in {table}")
    cases = [r["key"] for r in json.loads(panels.CASES.read_text())]
    for trial in ("quarter", "quarterfast", "qfill"):
        guards = load(trial + "_guards")
        cohort(guards, key=cases[:4], tick=[8, 16, 24])
        methods = ["exact", "match", "balance"]
        if trial == "qfill":
            methods = ["balance", "qLast", "qMix", "qDraft"]
            if not load("qfill_equality").full_equal.eq(8).all():
                raise ValueError("Missing quarter control")
        if trial == "quarter":
            methods.extend(["checkpoint", "graph"])
        c, pts = load(trial + "_clips"), load(trial + "_packets")
        cohort(c, key=cases[:2], method=methods, shift=[0, 8, 16, 24])
        if trial == "qfill" and not c.same_state.all():
            raise ValueError("Feedback from decoder into motion")
        stats = report.timings(c, pts, window=8)
        if not (
            guards.agreement.all()
            and guards.state_bytes.gt(0).all()
            and stats.blocks.eq(44).all()
            and c.look_ms.eq(600).all()
            and c.same_rng.all()
        ):
            raise ValueError("Unmatched quarter panels")
    guard_rows = load("guards")
    cohort(
        guard_rows,
        job=GUARDS,
        key=[r["key"] for r in json.loads(panels.CASES.read_text())[:4]],
    )
    if not (
        guard_rows[
            [
                "prefix_exact",
                "cancel_restored",
                "repeat_exact",
                "eager_exact",
                "foreign_rejected",
            ]
        ]
        .eq(True)
        .all()
        .all()
        and guard_rows.state_bytes.gt(0).all()
    ):
        raise ValueError("Rollback checks failed")
    drift = load("drift")
    confirm = drift[drift.job == "confirm"]
    cases = confirm.groupby("key").method.nunique()
    if len(cases) != 4 or not (cases == 4).all() or len(confirm) != 16:
        raise ValueError("Missing drift check")
    verify_color(load("chroma"))
    verify_coded_color(load("cast"))
    cohort(drift[drift.job == "highcast"], key=["call02"], method=["balance", "cast5"])
    agreement, matched = load("value_reference"), load("value_matches")
    for job in ("feedback", "linked"):
        verify_feedback(
            load(job + "_projection"), load(job + "_controls"), linked=job == "linked"
        )
        verify_reference_comparison(load(job + "_matches"), linked=job == "linked")
        cohort(drift[drift.job == job], key=SUBJECTS, method=FEEDBACK)
    noise = load("noise_reference")
    cohort(noise, key=SUBJECTS)
    if not noise[["noise", "sha", "latent", "silence"]].eq(24).all().all():
        raise ValueError("Changed noise reference")
    periodic = load("noise_repetition")
    for df in (periodic, drift[drift.job == "prior"]):
        cohort(df, key=SUBJECTS, method=["balance", "repeatZ", "meanZ"])
    for name in ("gap", "head", "shoulder"):
        vals = periodic[[name + str(x) for x in (7, 8, 9)]]
        if not (
            periodic.n.between(112, 140).all()
            and vals.abs().le(1).all().all()
            and np.allclose(
                vals.iloc[:, 1] - 0.5 * (vals.iloc[:, 0] + vals.iloc[:, 2]),
                periodic[name + "_delta"],
                atol=2e-6,
            )
        ):
            raise ValueError("Invalid noise repetition table")
    cohort(agreement, key=SUBJECTS)
    cohort(matched, layer=range(2, 48, 4))
    cohort(
        drift[drift.job == "readv"],
        key=SUBJECTS,
        method=["balance", "pairV", "staticV", "smoothV"],
    )
    if (
        not agreement[["noise", "sha", "latent", "silence"]].eq(24).all().all()
        or not matched.front.between(0, 1).all()
        or not matched.back.between(0, 1).all()
    ):
        raise ValueError("Unmatched anchor experiment")
    verify_gates(load("gates"))
    verify_angles(load("shape"), load("interventions"), load("intervention_speed"))
    verify_flow(load("motion"))
    appearance = load("appearance")
    ref = drift[
        drift.job.isin(
            {
                "face",
                "track",
                "field",
                "polish",
                "anchor",
                "marathon",
                "longface",
                "readv",
                "prior",
                "feedback",
                "linked",
                "highcast",
            }
        )
    ]
    reference = load("repeat_reference")
    cohort(reference, key=SUBJECTS)
    if (
        not reference[["noise", "latent", "sha", "full_sha", "silence"]]
        .eq(24)
        .all()
        .all()
    ):
        raise ValueError("Reference failed to repeat")
    verify_sink(load("anchor_build"), load("anchor_control"), load("anchor_hashes"))
    quiet_metrics.verify_layout(load("layout"))
    quiet_tests = []
    for job, who, scope in [
        ("rest", "call02", quiet_metrics.ARMS),
        ("view", "call02", quiet_metrics.DISPLAY),
        ("listener", "call02", quiet_metrics.TRACKING),
        ("listener2", "call07", quiet_metrics.TRACKING),
        ("watch", "call02", quiet_metrics.WATCH),
        ("watch2", "call07", quiet_metrics.WATCH),
        ("depth", "call02", quiet_metrics.DEPTH),
        ("depth2", "call07", quiet_metrics.DEPTH),
    ]:
        cost = load(job + "_cost")
        behavior = load(job + "_behavior")
        cohort(cost, key=[who], method=scope)
        cohort(behavior, key=[who], method=scope, panel=quiet_metrics.INTERVALS)
        if not (
            cost.n.eq(48).all()
            and cost.active.eq(0).eq(cost.method.eq("balance")).all()
            and behavior.n.eq(behavior.panel.map(quiet_metrics.SIZE)).all()
            and behavior.detected.between(0, behavior.n).all()
            and behavior.opened.between(0, behavior.detected).all()
        ):
            raise ValueError(f"Incomplete listening comparison in {job}")
        if scope in (quiet_metrics.WATCH, quiet_metrics.DEPTH) and not (
            behavior.iris_n.between(0, behavior.n).all()
            and np.isfinite(behavior[["pose", "pose95"]]).all().all()
            and cost.extra_mib.gt(0).all()
            and cost.prefill_ms.gt(0).all()
        ):
            raise ValueError("Missing gaze diagnostics")
        quiet_tests.append(cost.assign(job=job, n=384)[["job", "key", "method", "n"]])
    verify_video_grid(load("grid_turns"), load("grid_movies"), load("grid_audio"))
    grid.verify_display_path(load)
    grid.check_bytes(load("rate"), load("wire"))
    grid.output_settings(load("display_rate"), load("display_coded"))
    grid.check_expansion(load("display_coded"), load("adjusted"), load("photocheck"))
    confirm_grid(load)
    verify_codec(load("packets"), load("cadence"), load("bytes"))
    long = load("endurance")
    expected_pics = pd.concat(
        [
            ref[["job", "key", "method", "n"]],
            *quiet_tests,
        ]
    )
    columns = ["job", "key", "method", "n"]
    expected_pics.n = expected_pics.n // 4
    if sorted(appearance[columns].itertuples(index=False, name=None)) != sorted(
        expected_pics.itertuples(index=False, name=None)
    ):
        raise ValueError("Missing appearance comparison")
    for name, subjects, n in (
        ("face", SUBJECTS, 192),
        ("track", SUBJECTS, 192),
        ("field", SUBJECTS, 192),
        ("polish", SUBJECTS, 192),
        ("marathon", ["call07"], 1920),
        ("longface", ["call02"], 1920),
    ):
        data = drift[drift.job == name]
        arms = (
            ["balance", "tracked"]
            if name == "track"
            else ["cue", "balance", "portrait"]
        )
        if name == "field":
            arms = ["balance", "field", "subpixel"]
        if name == "polish":
            arms = ["balance", "fp32", "shrink"]
        cohort(data, key=subjects, method=arms)
        if not (
            data.n.eq(n) & data.windows.eq(n // 4) & data.late.between(0, n // 4)
        ).all():
            raise ValueError("Unexpected length of rollout")
        if name in ("face", "track", "field", "polish"):
            continue
        thirds = long[long.job == name]
        cohort(thirds, key=subjects, method=arms, panel=["start", "middle", "end"])
        if not thirds.n.eq(
            thirds.panel.map({"start": 375, "middle": 1170, "end": 375})
        ).all():
            raise ValueError("Wrong comparison interval")
    for name in ("face", "local_lighting"):
        cohort(
            load("field_" + name), key=SUBJECTS, method=["balance", "field", "subpixel"]
        )
        cohort(
            load("polish_" + name), key=SUBJECTS, method=["balance", "fp32", "shrink"]
        )
        cohort(load("track_" + name), key=SUBJECTS, method=["balance", "tracked"])
        cohort(
            load(name),
            key=SUBJECTS,
            method=["balance", "portrait", "align", "robust", "level", "field"],
        )
    print("H100 milliseconds per 32 ticks and halves")
    print(speed.round(2).to_string())
    print("Before encoding, 32-tick boundaries")
    p = load("seams")
    print(
        p[p["mode"] == "block"]
        .groupby("method")[["jump", "max9", "flash", "next", "next_acc"]]
        .median()
        .round(3)
    )
    print("Per-session medians, all four cue checks")
    print(
        confirm.groupby("method")[
            ["light", "color", "face", "detail", "head", "shoulder", "silent_open"]
        ]
        .median()
        .round(3)
    )
    print("VM replay and cuts")
    verify_replays(load, False)
    print("VM replay with listening prompts, same input timings")
    verify_replays(load, True)
    print("VM replay with receipt-dependent scheduling")
    verify_replays(load, True, recent=True)
    verify_replays(load, True, experiment="packed")
    check_joins(load("join_stats"))
    verify_replays(load, True, experiment="stitched")
    verify_replays(load, True, experiment="isolated")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--private", type=Path)
    cli.add_argument("--dest", type=Path, default=HERE)
    opts = cli.parse_args()
    if opts.private:
        export(opts.private, opts.dest)
    audit(opts.dest)
