"""Export numeric-only research results and re-run their integrity checks."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase2 import analyze
from phase2.evidence import save_numbers
from phase3 import panels
from phase3.records.common import KEY, cohort, finished, pairing
from phase3.records.playout import playback

from . import (
    alignment_report,
    attempts,
    bearing_report,
    boot_report,
    border_report,
    clock_report,
    combined_report,
    context_report,
    coupling_report,
    crossed_report,
    decisions,
    decode_report,
    deferred_report,
    delivery,
    direction_report,
    edge_report,
    efficiency,
    episodes,
    face_report,
    feature_report,
    frontier,
    gap_report,
    general_report,
    grid,
    guard_report,
    heap_report,
    idle_report,
    isolate_report,
    lattice_report,
    light_report,
    lineage_report,
    lookup_report,
    matrix_report,
    mouth_report,
    natural,
    origin_report,
    page_report,
    palette_report,
    path_stats,
    play_cue_report,
    propagation_report,
    provisional_report,
    pulse_report,
    quarter_budget,
    raster_report,
    receiver_report,
    repair,
    repeated_report,
    resampling,
    reset_report,
    response,
    resumption,
    rhythm,
    route_report,
    sensitivity_report,
    service_report,
    shoulder_report,
    slack,
    solver_report,
    space_report,
    span_report,
    spectral_report,
    stacked_report,
    sustain_report,
    switch_report,
    throughput,
    trajectory_report,
    transfer_report,
    waiting,
    warm,
)

# Add a reuse candidate only if its design-only qualification yielded modules.
SCREENS = (
    "ref1",
    "closing",
    "holdword",
    "solvergates",
    "tailgain",
    "cueread",
    "cuelast",
    "cuefresh",
    "cuethin",
    "completepcm",
    "regional",
    "energy",
    "precision",
    "short",
    "offsets",
    "mixed",
    "phaseangle",
    "exclude",
    "factor",
    "tile512",
)

ARM = ("direct", "hot", "compact")
FOLDER = Path(__file__).resolve().parent.parent / "evidence" / "phase4"


def clips(root, job, file, field="rows"):
    return pd.DataFrame(analyze.rows(root / job, file + ".jsonl", field))


def paired(root):
    spec = json.loads((root / "paired512" / "protocol.json").read_text())
    earlier = json.loads((root / "repeat" / "protocol.json").read_text())
    finished(root, "paired512", thermal=True)
    if (
        spec["seed_offset"] != earlier["seed_offset"]
        or spec["reuse_history"] != "single"
        or not all(
            spec[x]
            for x in (
                "cache_schedule",
                "pixels",
                "av_rows",
                "prepared_audio",
                "fused_rms",
            )
        )
    ):
        raise ValueError("Missing optimized path or changed seed")
    curr = pd.DataFrame(panels.validated(root, "paired512")).set_index(KEY).sort_index()
    orig = pd.DataFrame(panels.validated(root, "repeat")).set_index(KEY).sort_index()
    past = orig.loc[curr.index]
    checks = pd.DataFrame(
        {
            "pixels": curr.full_sha.eq(past.full_sha),
            "state": curr.latent_sha.eq(past.latent_sha),
            "source": curr.noise_sha.eq(past.noise_sha)
            & curr.seed.eq(past.seed)
            & curr.offset.eq(past.offset),
        }
    )
    same = curr.xs("exact", level="method").full_sha.eq(
        curr.xs("checkpoint", level="method").full_sha
    )
    if not same.all() or not checks.all().all():
        raise ValueError("Incompatible inputs, seed or output")
    blocks = []
    for (k, i, m), r in curr.iterrows():
        width = 1 if m == "native" else 2
        costs = np.asarray(r.ms).reshape(-1, width)
        for j, block in enumerate(costs):
            blocks.append(
                {
                    "key": k,
                    "shift": i,
                    "method": m,
                    "block": j,
                    "ms": block.sum(),
                    "late": np.sum(block > 1280 / width),
                }
            )
    return {
        "pairs": checks.reset_index(),
        "speed": pairing(root, "paired512"),
        "blocks": pd.DataFrame(blocks),
    }


def verify_paired(checks, costs, blocks):
    names = ("native", "checkpoint", "exact", "joint")
    cohort(checks, key=natural.CASES, shift=(0, 8, 16, 24), method=names)
    cohort(costs, method=names)
    k = ["key", "shift", "block"]
    values = blocks.pivot(index=k, columns="method", values="ms")
    if not (
        checks[["pixels", "state", "source"]].all().all()
        and set(values) == set(names)
        and len(values) == 158
        and values.gt(0).all().all()
        and np.isfinite(values).all().all()
        and not blocks.duplicated(KEY + ["block"]).any()
        and set(values.index.droplevel("block"))
        == set(checks[k[:2]].itertuples(index=False, name=None))
        and costs.blocks.eq(158).all()
    ):
        raise ValueError("Missing 32-tick measurements or failed reproduction")
    for r in costs.itertuples():
        ref = values[r.method]
        if not (
            np.allclose(np.percentile(ref, [50, 95]), [r.p50, r.p95], atol=0.01)
            and r.late == blocks[blocks.method.eq(r.method)].late.sum()
        ):
            raise ValueError("Inconsistent paired totals")

    def estimates(x):
        return (
            x.checkpoint.median() / x.exact.median(),
            x.checkpoint.median() / x.joint.median(),
        )

    omitted = []
    for i in ("case-1-", "case-2-", "case-3-", "case-4-", "call07", "call02"):
        omitted.append(
            estimates(values[~values.index.get_level_values("key").str.contains(i)])
        )
    print(costs.round(2).to_string(index=False))
    print(
        "Speed ratios, exact / corrected, all and min-max dropping one portrait or one source"
    )
    print(
        np.round(
            [estimates(values), np.min(omitted, axis=0), np.max(omitted, axis=0)], 3
        )
    )


def verify_paths(cuts):
    if set(cuts.prefix) != {12, 36}:
        raise ValueError("Missing prefix")
    for n in (12, 36):
        d = cuts[cuts.prefix == n]
        pairs = [(i, j) for j in range(4, n + 1) for i in range(max(0, j - 10), j - 3)]
        cohort(
            d.assign(pair=list(zip(d.start, d.stop, strict=True))),
            key=natural.PORTRAITS,
            method=("balance", "attendMiddle"),
            pair=pairs,
        )
    if not (
        cuts.blocks.eq(cuts.stop - cuts.start).all()
        and cuts.opened.between(0, cuts.blocks * 8).all()
        and np.allclose(cuts.score, cuts.worst * 0.7 + cuts.average * 0.3)
        and np.isfinite(cuts.drop(columns=["key", "method"])).all().all()
    ):
        raise ValueError("Invalid quiet path")
    print(
        "Quiet return candidates in range on all four measures (each horizon scored separately)"
    )
    print(cuts.assign(ok=cuts.worst.le(1)).groupby("prefix").ok.agg(["sum", "size"]))


def opening(root):
    finished(root, "opening", thermal=True)
    spec = json.loads((root / "opening" / "protocol.json").read_text())
    if spec["pairs"] != 5 or spec["repeats"] != 6 or tuple(spec["arms"]) != ARM:
        raise ValueError("Unexpected startup design")
    return {
        name: pd.DataFrame(analyze.rows(root / "opening", name + ".jsonl"))
        for name in ("requests", "branches", "storage")
    }


def verify_opening(requests, branches, storage):
    dims = {"key": natural.PORTRAITS, "method": ARM}
    cohort(requests, **dims, repeat=range(6), tick=(0, 25, 57, 89, 121, 153))
    cohort(branches, **dims, tick=range(25, 186, 16))
    cohort(storage, key=natural.PORTRAITS)
    rebuilt = branches.method.eq("compact") & (branches.tick - 25).mod(32).ne(0)
    if not (
        requests[["pixels", "coded"]].all().all()
        and branches[["quiet", "decoded_prefix", "audio", "speech", "cursor"]]
        .all()
        .all()
        and branches.rebuilds.eq(rebuilt).all()
        and branches.decoded.eq(branches.tick + 32).all()
        and storage.peak.ge(storage.resident).all()
        and storage.resident.gt(storage.small).all()
        and storage.raw.eq(185 * 384 * 512 * 3).all()
        and (requests[["render_ms", "encode_ms"]] > 0).all().all()
        and (branches[["first", "next_ms", "wire", "lead_ms"]] > 0).all().all()
        and (storage.drop(columns="key") > 0).all().all()
    ):
        raise ValueError("Invalid quiet prefix timing, restored audio or state")
    x = requests.assign(total=requests.render_ms + requests.encode_ms)
    y = (
        x.groupby(["key", "method", "repeat"])[["render_ms", "encode_ms", "total"]]
        .sum()
        .reset_index()
    )
    print("7.40 s opening, ms. Only the prefix can be reused.")
    print(y.groupby(["key", "method"]).median(numeric_only=True).round(3))
    a = y.pivot(index=["key", "repeat"], columns="method", values="total")
    print("Paired hot speed ratios", (a.direct / a.hot).describe().round(2).to_dict())
    # Amortize the observed build cost over n uses of the SAME portrait.
    a = y.merge(storage[["key", "prime"]], on="key", validate="m:1")
    for n in (1, 2, 10, 100, 500):
        cost = a.total + a.prime.where(a.method != "direct", 0) / n
        print(
            "Calls",
            n,
            "median cost",
            cost.groupby(a.method).median().round(2).to_dict(),
        )
    print("First render after speech, by midpoint and method")
    print(
        branches.groupby(["method", (branches.tick - 25).mod(32)])["first"]
        .agg(["median", "max"])
        .round(2)
    )
    print(storage.to_string(index=False))


def admission(root):
    d = playback(root, ("admit",), ("admitcut",), control="joint7")
    for job in ("admit", "admitcut"):
        d[job + "_source"] = waiting.source_control(root, job)
    return d


def assess(
    turns,
    cuts,
    sound,
    movies,
    source,
    cut_source,
    *,
    modes=waiting.MODES,
    jobs=("admit",),
    stop_job="admitcut",
):
    marks = waiting.boundaries(turns, source, modes, range(0, 32, 4 // len(jobs)))
    cohort(
        cuts,
        case=["answer"],
        method=modes,
        phase=[16, 0, 24, 8, 20, 26, 30, 14],
    )
    cohort(
        cut_source,
        case=["answer"],
        mode=modes,
        phase=[16, 0, 24, 8, 20, 26, 30, 14],
    )
    event = {16: 347, 0: 35, 24: 185, 8: 500, 20: 635, 26: 80, 30: 1015, 14: 1265}
    if not cuts.cut.eq(cuts.phase.map(event)).all():
        raise ValueError("Different cut times")
    for data, voices in ((sound, modes[1:]), (movies, modes)):
        for i, job in enumerate(jobs):
            cohort(
                data[data.job == job],
                method=voices,
                name=waiting.SOURCES,
                phase=[16 + i * 2],
            )
        cohort(data[data.job == stop_job], method=modes, name=["answer"], phase=[16])
        if set(data.job) != {*jobs, stop_job}:
            raise ValueError("Unexpected movie")
    print(
        analyze.playback_summary(turns, control="joint7", archived=True)
        .round(2)
        .to_string(index=False)
    )
    print(analyze.cut_summary(cuts).round(3).to_string(index=False))
    trials = turns.merge(marks, on=waiting.PACKET, validate="1:1")
    stats = []
    base = trials[trials["mode"] == "joint7"]
    stop = cuts[cuts.method == "joint7"].set_index("phase")
    for arm in modes:
        g = trials[trials["mode"] == arm]
        c = cuts[cuts.method == arm].set_index("phase").loc[stop.index]
        advance = (
            g.groupby("case").delay.median()
            <= base.groupby("case").delay.median() + 0.05
        )
        stats.append(
            {
                "mode": arm,
                "median": g.delay.median(),
                "p95": g.delay.quantile(0.95),
                "gain": g.gain.mean(),
                "paired": g.gain.median(),
                "earlier": (g.gain > 0.05).sum(),
                "later": (g.gain < -0.05).sum(),
                "sounds": g.exact.all()
                and not g[["inserted", "overlap", "gaps"]].any().any(),
                "late": g.late.sum(),
                "old_growth": (c.old_motion > stop.old_motion + 40).sum(),
                "mute_ok": not c[
                    ["sound_after_mute", "sent_prefix_error", "late_speech_packets"]
                ]
                .any()
                .any(),
                "hold": c.hold_ms.max(),
                "case_ok": advance.all(),
                "max_old": c.old_motion.max(),
            }
        )
    print(pd.DataFrame(stats).round(2).to_string(index=False))
    return marks


def export(root, dest):
    mouth_report.check_upper(root)
    tables = {
        **paired(root),
        **opening(root),
        **page_report.export(root),
        **admission(root),
        **decisions.export(root),
        **clock_report.export(root),
        **clock_report.carried(root),
        **clock_report.reserve(root),
        **stacked_report.export(root),
        **warm.export(root),
        **heap_report.export(root),
        **trajectory_report.export(root),
        **boot_report.export(root),
        **provisional_report.export(root),
        **provisional_report.repeat_export(root),
        **repeated_report.export(root),
        **guard_report.export(root),
        **service_report.export(root),
        **shoulder_report.export(root),
        **switch_report.export(root),
        **decode_report.export(root),
        **lineage_report.export(root),
        **rhythm.export(root),
        "rest_paths": resumption.paths(root),
        "rest_peaks": pd.concat(
            [resumption.export(root, job) for job in resumption.JOBS], ignore_index=True
        ),
        **route_report.export(root),
        "route_launch": route_report.projections(root),
        **page_report.dispatch(root),
        **idle_report.export(root),
        "first_look": pd.read_csv(root / "firstlook.csv"),
        "first_guard": pd.read_csv(root / "firstsafe.csv"),
        **lookup_report.export(root),
        **origin_report.export(root),
        **isolate_report.export(root),
        **isolate_report.export(root, "bodyfill"),
        **isolate_report.export(root, "bodydose"),
        **isolate_report.harmonic_export(root),
        **isolate_report.received_export(root),
        **isolate_report.received_export(root, "bodytext"),
        **isolate_report.band_export(root),
        "motion_span": span_report.export(root),
        **lookup_report.lifetime(root),
        **lookup_report.buffers(root),
        **{
            k: v
            for prefix in lookup_report.TRIALS
            for k, v in lookup_report.paced_export(root, prefix).items()
        },
        "fork_recode": stacked_report.counterfactual(root),
        **delivery.export(root),
        **attempts.export(root),
        **response.export(root),
        **efficiency.export(root, SCREENS),
        **matrix_report.export(root),
        **matrix_report.export(root, project=True),
        **light_report.export(root),
        **reset_report.export(root),
        **spectral_report.export(root),
        **receiver_report.export(root),
        "restoration": receiver_report.paired_target(root),
        **lattice_report.export(root),
        **edge_report.export(root),
        **border_report.export(root),
        **throughput.export(root),
        **transfer_report.export(root),
        **combined_report.export(root),
        **grid.export(root),
        **coupling_report.export(root),
        **space_report.export(root),
        **space_report.body_results(root),
        "geometry": combined_report.image_data(root),
        **dict(
            zip(
                ("more_agreement", "more_times"),
                combined_report.read(root, combined_report.REPEAT),
                strict=True,
            )
        ),
        **deferred_report.export(root),
        "overwrite": deferred_report.pressure(root),
        **sensitivity_report.export(root),
        **bearing_report.export(root),
        **bearing_report.inspect(root),
        **feature_report.export(root),
        "personal": feature_report.calibrated(root),
        "other": feature_report.other(root),
        "intratick": feature_report.double(root),
        "crossvoice": feature_report.double(root, "crossvoice"),
        "facescale": feature_report.double(root, "facescale"),
        **direction_report.export(root),
        **direction_report.slots(root),
        **gap_report.export(root),
        **general_report.export(root),
        **crossed_report.export(root),
        **solver_report.export(root),
        **raster_report.export(root),
        "raster_motion": span_report.export(
            root, job_name="rasterspan", source=raster_report.MOTION
        ),
        **play_cue_report.export(root),
        **frontier.export(root),
        **slack.export(root),
        **sustain_report.export(root),
        **context_report.export(root),
        **palette_report.export(root),
        **alignment_report.export(root),
        **face_report.export(root),
        "face_cadence": face_report.cadence_export(root),
        "face_repeat": face_report.cadence_export(root, "newtint"),
        "mouth_pixels": mouth_report.export(root),
        "propagation": propagation_report.export(root),
        **repair.export(root),
        "cut_codec": repair.codecs(root),
        "pose_coordinates": path_stats.extract(root),
        "pose_readout": path_stats.actual(root),
        "pose_cost": path_stats.pool_work(root),
        **{f"cut_{job[3:]}": repair.motion(root, job) for job in repair.STUDIES},
        **episodes.export(root),
        "tail_words": episodes.last_word(root),
        "pause_pixels": episodes.pixel_export(root),
        **natural.short(root),
        **natural.release(root),
        **natural.pauses(root),
        **natural.feedback(root),
        **pulse_report.export(root),
        "paths": clips(root, "pathcheck", "cuts"),
        "simulation": pd.concat(
            [
                waiting.simulation(pd.read_csv(root / f"admit{i}.csv"), i)
                for i in waiting.GRIDS
            ]
        ),
    }
    tables["quarter_limits"] = quarter_budget.bounds(
        tables["availability"], tables["preview_speed"]
    )
    tables["frontier"] = frontier.summarize(
        frontier.solve(tables["availability"], tables["service"])
    )
    tables["changes"] = waiting.boundaries(tables["turns"], tables["admit_source"])
    tables["acceleration"] = frontier.acceleration(
        tables["availability"], tables["service"], tables["lookup_turns"]
    )
    dest.mkdir(exist_ok=True, parents=True)
    for name, df in tables.items():
        save_numbers(df, dest / (name + ".csv"))


def audit(folder):
    def load(name):
        return pd.read_csv(folder / (name + ".csv"))

    print(
        deferred_report.assess(
            load("snapshots"), load("snapshot_guards"), load("snapshot_time")
        ).round(3)
    )
    for table in heap_report.verify(
        *(
            load("heap_" + key)
            for key in ("history", "forced", "ambient", "cuts", "movies")
        )
    ):
        print(table.round(4).to_string())
    print(route_report.check_projections(load("route_launch")).round(6).to_string())
    for table in route_report.verify(
        *(load("route_" + k) for k in ["exact", "time", "graphs"])
    ):
        print(table.round(4).to_string())
    for table in (*rhythm.audit(load), *rhythm.audit(load, repeat=True)):
        print(table.round(4).to_string())
    print(
        resumption.check(
            load("rest_peaks"),
            {
                rhythm.ADAPT: load("rest_decisions"),
                trajectory_report.REPEAT: load("rep_decisions"),
            },
        )
        .round(4)
        .to_string()
    )
    print(resumption.timecourse(load("rest_paths"))[1].round(5).to_string(index=False))
    print(
        resumption.mediation(load("rest_paths"), load("rest_peaks"))
        .round(6)
        .to_string()
    )
    print(
        boot_report.check(load("boot_cost"), load("boot_repeat")).round(2).to_string()
    )
    print(provisional_report.check(load))
    print(quarter_budget.check(load))
    print(quarter_budget.observed(load))
    print(provisional_report.repeat_check(load))
    print(
        provisional_report.check_endings(load("recheck_ending"), load("recheck_pauses"))
    )
    print(quarter_budget.observed(load, repeat=True))
    repeated_report.audit(load)
    repeated_report.audit(load, "replica")
    print(guard_report.check(load))
    print(service_report.check(load))
    print(shoulder_report.check(load).round(4).to_string(index=False))
    effects, histories = switch_report.check(load)
    print(effects.to_string(index=False))
    print(
        switch_report.schedules(load("switch_events"), load("switch_video"))[1]
        .round(4)
        .to_string()
    )
    print(
        histories.pivot(
            index=["job", "panel", "tick", "metric"], columns="history", values="change"
        )
    )
    print(decode_report.check(load))
    for table in lineage_report.compare(load):
        print(table.round(5).to_string())
    transfer, rate, screen = trajectory_report.verify(
        *(load("travel_" + k) for k in ("timing", "scores", "motion"))
    )
    print(transfer.round(4).to_string(), rate.round(3).to_string(), screen)
    print(stacked_report.verify_fork(load("fork_recode")).to_string())
    print(lookup_report.staged(load("staging_memory"), load("staging_times")).round(3))
    for prefix in lookup_report.TRIALS:
        for table in lookup_report.paced_check(
            *(
                load(prefix + "_" + n)
                for n in ("turns", "cuts", "sound", "movies", "signals")
            ),
            prefix=prefix,
        ):
            print(table.round(4).to_string())
    print(lookup_report.compare_scans(load).round(4).to_string())
    for table in span_report.compare(load("motion_span")):
        print(table.round(4).to_string())
    print(isolate_report.reference(load).round(4).to_string())
    for job in ("bodyfill", "bodydose", "bodykeys", "bodytext", "bodyband"):
        for table in isolate_report.harmonics(load, job):
            print(table.round(4).to_string())
    for table in isolate_report.harmonics(load):
        print(table.round(4).to_string())
    for table in isolate_report.compare(load):
        print(table.round(4).to_string())
    for table in origin_report.compare(load):
        print(table.round(4).to_string())
    for table in lookup_report.verify(*(load(key) for key in lookup_report.NAMES)):
        print(table.round(4).to_string())
    print(
        lookup_report.repeat_costs(
            load("life"),
            load("life_registered"),
            load("life_slabs"),
            load("life_allocation"),
            load("life_build"),
        )
        .round(4)
        .to_string(index=False)
    )
    for name in ("life", "life_registered", "life_slabs"):
        print(
            name,
            lookup_report.reuse_sensitivity(load(name)).round(3).to_string(index=False),
        )
    print(feature_report.assess(load("readout")).round(4))
    cost = load("direction_cost")
    rotations = [load("rotation_" + k) for k in ("cases", "speed", "check")]
    print(space_report.coverage(*rotations).round(4))
    print(
        space_report.body_check(
            load("regional640"),
            load("regional640_speed"),
            load("coupling_images"),
            load("grid_images"),
        )
        .round(4)
        .to_string()
    )
    print(
        space_report.audit(
            load("space_cases"),
            *[d[d.job.eq(space_report.BAND)] for d in rotations[1:]],
            load("coupling_images"),
            load("grid_images"),
        )
        .round(5)
        .to_string(index=False)
    )
    print(direction_report.transfer(load("direction_fit"), load("facescale")).round(4))
    axis, portraits, clips, passed = direction_report.effects(
        load("direction_effect"), cost
    )
    print(axis.round(5).to_string(index=False))
    print(
        "Signed direction test",
        passed,
        portraits.round(4).to_dict(),
        clips.round(4).to_dict(),
        "copy/add median ms",
        round(cost.ms.median(), 4),
    )
    print(
        direction_report.time_slots(
            load("slot_effect"), load("slot_cost"), load("direction_effect"), cost
        )
        .round(5)
        .to_string(index=False)
    )
    print(bearing_report.check(load("bearing")).round(4))
    print(bearing_report.reference_check(load("openings")).round(4))
    print(
        "Overwritten checkpoints replayed",
        deferred_report.verify_pressure(load("overwrite")),
    )
    waiting.bound(pd.read_csv(folder.parent / "phase3" / "packed_turns.csv"))
    print(
        combined_report.audit(load("layout_agreement"), load("layout_times"))
        .round(3)
        .to_string()
    )
    print(combined_report.images(load("geometry")).round(4))
    print(
        grid.evaluate(load("grid_images"), load("grid_cost"))
        .round(4)
        .to_string(index=False)
    )
    print(
        coupling_report.audit(
            load("coupling_images"),
            load("coupling_speed"),
            load("coupling_noise"),
            load("grid_images"),
        )
        .round(3)
        .to_string(index=False)
    )
    print(
        combined_report.audit(
            load("more_agreement"),
            load("more_times"),
            methods=combined_report.JOBS["layout768"],
            repeat=True,
        )
        .round(3)
        .to_string()
    )
    print(
        natural.check_feedback(load("pulse_behavior"), load("pulse_cost"))
        .round(4)
        .to_string()
    )
    print(feature_report.personal(load("personal")).round(4))
    print(feature_report.transfer(load("other"), load("personal")).round(4))
    for table in [
        *feature_report.slices(load("intratick")),
        *feature_report.variation(load("crossvoice"), load("intratick")),
        *feature_report.location(load("facescale"), load("crossvoice")),
    ]:
        print(table.round(4).to_string())
    clock_report.audit(load, assess)
    clock_report.chain_audit(load, assess)
    clock_report.reserve_audit(load, assess)
    stacked_report.audit(load, assess)
    decisions.audit(load("veto"), load("choose"), load("shadow"))
    assess(
        *(
            load("reserve_" + k)
            for k in ("turns", "cuts", "sound", "movies", "source", "cut_source")
        ),
        modes=decisions.MODES,
        jobs=decisions.JOBS,
        stop_job=decisions.STOP,
    )
    s = load("simulation")
    waiting.verify_simulation(s)
    print(s[s.grid.eq(4)].round(2).to_string(index=False))
    marks = assess(
        *(
            load(k)
            for k in (
                "turns",
                "cuts",
                "sound",
                "movies",
                "admit_source",
                "admitcut_source",
            )
        )
    )
    pd.testing.assert_frame_equal(
        marks, load("changes"), check_dtype=False, atol=0.0001
    )
    for table in page_report.overlap(
        *(load("page_" + k) for k in ("turns", "cuts", "sound", "movies", "signals"))
    ):
        print(table.round(3).to_string(index=False))
    print(warm.work(load("warm_turns")).round(3).to_string())
    print(
        warm.compare(*(load("warm_" + k) for k in ("turns", "cuts", "sound", "movies")))
        .round(2)
        .to_string(index=False)
    )
    print(
        delivery.compare(
            *(load("lane_" + k) for k in ("turns", "cuts", "sound", "movies", "edges"))
        )
        .round(4)
        .to_string(index=False)
    )
    print(attempts.verify_grid(load("retry_grid")).to_string(index=False))
    print(
        attempts.compare(
            *(load("retry_" + k) for k in ("turns", "cuts", "sound", "movies"))
        )
        .round(4)
        .to_string(index=False)
    )
    print(
        repair.compare_codecs(load("cut_codec"), load("cut_result"))
        .round(5)
        .to_string(index=False)
    )
    for job, prior in [
        ("cutmotion", None),
        ("cutlocal", "cut_motion"),
        ("cutpath", "cut_local"),
        ("cutlate", None),
        ("cutnew", None),
        ("cutmid", None),
        ("cutcode", "cut_path"),
        ("cutsteady", None),
        ("cutreturn", "cut_code"),
        ("cutbrake", None),
    ]:
        print(job)
        print(
            repair.compare_motion(
                load(f"cut_{job[3:]}"),
                load("cut_result"),
                load("cut_codec"),
                repeat=load(prior) if prior else None,
                job=job,
            )
            .round(4)
            .to_string(index=False)
        )
    print(path_stats.audit(load("pose_coordinates")).round(3))
    print(path_stats.check_pool(load("pose_cost")).round(3))
    readout = load("pose_readout")
    for job in ("cutpath", "cutlate"):
        controls = repair.compare_motion(
            load(f"cut_{job[3:]}"),
            load("cut_result"),
            load("cut_codec"),
            repeat=load("cut_local") if job == "cutpath" else None,
            job=job,
            readouts=readout,
        )
        print(
            controls[controls.method.isin(readout.method)]
            .round(4)
            .to_string(index=False)
        )
    speed = load("cut_times")
    print(repair.compare(speed, load("cut_result")).round(5).to_string(index=False))
    past = pd.read_csv(folder.parent / "phase3" / "isolated_cuts.csv")
    print(
        repair.fits(speed, past[past.method == "joint7"], 40)
        .round(3)
        .to_string(index=False)
    )
    print(response.verify(load("responses")).round(6).to_string(index=False))
    idle_report.check(load, assess)
    ordinary = load("idle_virtual")
    lookahead = load("first_look")
    print(idle_report.openings(lookahead, ordinary[ordinary["mode"] == "joint7"]))
    print(
        idle_report.openings(
            load("first_guard"), lookahead[lookahead.minimum.eq(7)], guarded=True
        )
    )
    play_cue_report.check(load, assess)
    print(raster_report.check(load).round(3).to_string())
    for data in raster_report.motion(load):
        print(data.round(4).to_string())
    print(resampling.check(load).round(4).to_string())
    for summary in (*crossed_report.check(load), *solver_report.check(load)):
        print(summary.round(4).to_string())
    portrait = general_report.summary(load("portrait_turns"), load("portrait_service"))
    print(portrait.round(4).to_string())
    print(general_report.decision(portrait).to_string())
    print(
        general_report.body_report(load("portrait_turns"), load("portrait_body"))
        .round(4)
        .to_string()
    )
    for frame in general_report.transfer(load("portrait_turns")):
        print(frame.to_string())
    runs = load("open_runs")
    for result in gap_report.check(load("gap_cases"), load("gap_speed"), runs):
        print(result if isinstance(result, bool) else result.round(5).to_string())
    print(episodes.sensitivity(runs, load("tail_words")).to_string())
    print(episodes.pixels(load("pause_pixels"), runs).round(5).to_string(index=False))
    print(episodes.returns(load("pause_pixels")).round(4).to_string(index=False))
    for job in episodes.STUDIES:
        if job == "gapcode":
            source = load("gap_cases")
        elif job in ("mouthmap", "releasecue"):
            source = load("short" if job == "mouthmap" else "ease_short")
        else:
            source = load("screen_cases")
            source = source[source.job.eq(job)]
        summary = episodes.inspect(runs, source, job)
        print(job, summary.loc[episodes.TH].round(5).to_string())
        if job in efficiency.DYNAMIC:
            arm = {
                "factor": "guided",
                "closing": "edgeQuarter",
                "holdword": "holdStart",
                "tailgain": "tailRamp",
                "cueread": "middle8",
                "cuelast": "hold28",
                "cuefresh": "hold28",
                "cuethin": "hold28",
                "solvergates": "secondLip",
            }[job]
            print(episodes.contrasts(runs, job, arm, "joint").to_string(index=False))
    tables = efficiency.audit(
        *(load("screen_" + k) for k in ("cases", "speed", "calibration", "heads")),
        SCREENS,
    )
    for table in tables:
        print(table.round(4).to_string(index=False))
    main = tables[2]
    for job in efficiency.EDGES:
        edges = episodes.edges(runs, job).join(
            main[main.job.eq(job)].set_index("method").pass_all, how="inner"
        )
        edges["qualified"] = edges.all(axis=1)
        print(job, edges.to_string())
    _, kernel = matrix_report.score(load("matrix_result"), load("matrix_times"))
    _, projections = matrix_report.score(
        load("projection_result"), load("projection_times"), project=True
    )
    print(projections.round(6).to_string(index=False))
    print(kernel.round(5).to_string(index=False))
    print(
        throughput.audit(
            *(
                load(k)
                for k in (
                    "wide_reuse",
                    "wide_match",
                    "attention_error",
                    "attention_cost",
                    "packed_kernels",
                )
            )
        )
        .round(6)
        .to_string(index=False)
    )
    print(
        receiver_report.native_signatures(load("receiver_input"), load("signature"))
        .round(5)
        .to_string()
    )
    comparison = lattice_report.audit(load("lattice"))
    print(comparison[comparison.method.eq("blind")].round(5).to_string(index=False))
    print(
        edge_report.summarize(load("edge"), load("edge_fit"))
        .round(5)
        .to_string(index=False)
    )
    print(transfer_report.audit_micro(load("transfer")).round(5).to_string())
    print(
        transfer_report.audit_download(load("download"), load("download_setup"))
        .round(5)
        .to_string()
    )
    response_curves, order = sensitivity_report.analyze(load("impulses"))
    print(response_curves.round(5).to_string(index=False), order)
    light = light_report.analyze(
        load("light_path"),
        *(
            pd.read_csv(folder.parent / "phase3" / (name + ".csv"))
            for name in ("display_coded", "adjusted", "photocheck")
        ),
    )
    print(light.round(6).to_string(index=False))
    name, effects, reset = reset_report.evaluate(
        load("reset_design"), load("reset_check"), load("light_path")
    )
    print("Encoder", name)
    print(effects.round(6).to_string(index=False))
    print(reset.round(6).to_string(index=False))
    anchors = spectral_report.evaluate(
        *(
            load(k)
            for k in ("frequency", "spectrum", "anchor", "anchor_speed", "anchor_setup")
        )
    )
    print(anchors.round(4).to_string())
    display = receiver_report.compare(
        load("receiver_input"),
        load("receiver"),
        load("receiver_frames"),
        *(
            pd.read_csv(folder.parent / "phase3" / (name + ".csv"))
            for name in ("display_coded", "photocheck")
        ),
    )
    print(display.round(4).to_string(index=False))
    target = receiver_report.restoration(load("restoration"))
    print(target.groupby("method").screen.agg(["sum", "size"]).to_string())
    print(slack.check(load).round(3).to_string())
    print(sustain_report.check(load).round(3).to_string())
    speed = frontier.acceleration(
        load("availability"), load("service"), load("lookup_turns")
    )
    pd.testing.assert_frame_equal(
        speed, load("acceleration"), check_dtype=False, atol=0.001
    )
    print(
        speed[speed.service.eq(95) & speed.extra.eq(160)]
        .round(2)
        .to_string(index=False)
    )
    bounds = frontier.summarize(frontier.solve(load("availability"), load("service")))
    pd.testing.assert_frame_equal(
        bounds, load("frontier"), check_dtype=False, atol=0.001
    )
    print(
        bounds[(bounds.service == 95) & (bounds.extra == 160)]
        .round(2)
        .to_string(index=False)
    )
    print(
        context_report.check(load("influence"), load("context"), load("vectors"))
        .round(4)
        .to_string()
    )
    for part in palette_report.audit(load("palette"), load("palette_residual")):
        print(part.round(5).to_string())
    print(
        alignment_report.audit(load("alignment"), load("palette"))
        .round(5)
        .to_string(index=False)
    )
    print(
        alignment_report.display(load("camera_motion")).round(5).to_string(index=False)
    )
    print(
        alignment_report.select(load("face_color"), load("face_grid"))
        .round(5)
        .to_string(index=False)
    )
    print(
        alignment_report.select(load("face_grid"), load("face_parts"), ablate=True)
        .round(5)
        .to_string(index=False)
    )
    print(alignment_report.localized(load("color_parts")).round(5).to_string())
    print(
        border_report.audit(load("border"), load("border_checks")).round(6).to_string()
    )
    print(mouth_report.evaluate(load("mouth_pixels")).round(5))
    print(
        face_report.cadence_check(load("face_cadence"), load("face_confirm"))[0]
        .round(5)
        .to_string()
    )
    print(
        face_report.cadence_check(load("face_repeat"), load("face_confirm"), "newtint")[
            0
        ]
        .round(5)
        .to_string()
    )
    for table in face_report.audit(load("face_service"), load("face_confirm")):
        print(table.round(5).to_string())
    print(alignment_report.raw(load("color_input")).round(5).to_string())
    print(propagation_report.evaluate(load("propagation")).round(4))
    print(pulse_report.verify(load("pulse_mirror")).round(4).to_string(index=False))
    verify_paths(load("paths"))
    verify_opening(load("requests"), load("branches"), load("storage"))
    print(page_report.verify(load("allocated"), load("moves")).round(2))
    print(load("allocated").round(2).to_string(index=False))
    verify_paired(load("pairs"), load("speed"), load("blocks"))
    print(
        natural.short_summary(load("short"), load("short_speed"), load("repeat"))
        .round(5)
        .to_string(index=False)
    )
    print(
        natural.check_release(
            load("ease_short"), load("ease_short_speed"), load("ease_repeat")
        )
        .round(5)
        .to_string(index=False)
    )
    print(
        natural.long_summary(load("pause_behavior"), load("pause_cost"))
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--private", type=Path)
    parser.add_argument("--dest", type=Path, default=FOLDER)
    args = parser.parse_args()
    if args.private:
        export(args.private, args.dest)
    audit(args.dest)
