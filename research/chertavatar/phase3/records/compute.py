"""Throughput and exactness of projection, graph and rollback optimizations."""

import json

import numpy as np
import pandas as pd

from phase2 import analyze

from .. import panels, report
from .common import KEY, cohort, finished, pairing
from .speech import articulation


def activity(name):
    """Heuristic buckets for the pinned CUPTI build, counted exactly once."""
    s = name.lower()
    for label, keys in (
        ("layout", ("nchwtonhwc", "nhwctonchw")),
        ("convolution", ("fprop", "conv_fwd", "conv3d", "conv2d")),
        ("attention", ("flash_fwd", "flash_attn", "fmha")),
        ("matmul", ("nvjet", "gemm", "cutlass")),
        (
            "fusion",
            (
                "apply_rotation(",
                "normalize<",
                "normalize_silu",
                "denominator<",
                "grouped<",
                "exchange(",
            ),
        ),
        ("copy", ("catarray", "memcpy", "memset", "copy_kernel", "direct_copy")),
        ("elementwise", ("elementwise",)),
        ("reduce", ("reduce_kernel", "norm_kernel")),
    ):
        if any(k in s for k in keys):
            return label
    return "other"


def kernel_table(root, jobs=("profilebase", "profilep")):
    rows = []
    for job in jobs:
        m = finished(root, job, thermal=True)
        config = json.loads((root / job / "protocol.json").read_text())
        if (
            m["passes"] != 2
            or m["eager"] != 0
            # Six warm-up, four preroll, two profiled halves. Two solver passes each.
            or m["replays"] != (6 + 4 + 2) * 2
            or not all(
                config.get(flag)
                for flag in ("calibrate", "shared", "cue_cache", "normalized_text")
            )
            or bool(config.get("pixels")) != (job in {"profilep", "prof512", "prof768"})
        ):
            raise ValueError("Unmatched GPU profiling pass")
        for tick in (64, 80):
            info = json.loads((root / job / f"pass{tick}.json").read_text())
            for k in info["kernels"]:
                rows.append((job, tick, activity(k["name"]), k["total_ms"], k["count"]))
    keys = ["job", "tick", "method"]
    df = pd.DataFrame(rows, columns=keys + ["ms", "calls"])
    if not (df.calls.gt(0).all() and df.ms.ge(0).all() and np.isfinite(df.ms).all()):
        raise ValueError("Invalid device event")
    summary = df.groupby(keys).sum().reset_index()
    if (
        set(summary.job) != set(jobs)
        or not summary.groupby(["job", "tick"]).ms.sum().gt(0).all()
    ):
        raise ValueError("Missing profiling data")
    return summary


def sink_cost(root):
    path = root / "sinkpair"
    done = finished(root, "sinkpair", thermal=True)
    build = pd.DataFrame(analyze.rows(path, "build.jsonl"))
    steps = pd.DataFrame(analyze.rows(path, "stage.jsonl"))
    anchor = pd.DataFrame(analyze.rows(path, "first.jsonl"))
    if not all(
        done[mode]["replays"] > 0 and done[mode]["eager"] == 0
        for mode in ("base", "anchor")
    ):
        raise ValueError("Both static and ordinary graphs must be active")
    keys = ["case-1-call07", "case-1-call02"]
    cohort(anchor, key=keys)
    cohort(steps[steps.warm], key=keys, method=["ambient", "isolated"], shift=[0])
    cohort(
        steps[~steps.warm],
        key=keys,
        method=["ambient", "isolated"],
        shift=[0, 8, 16, 24],
    )
    stage = steps[~steps.warm].groupby(["key", "method"]).ms.median().rename("stage_ms")
    costs = build.join(stage, on=["key", "method"])
    match = panels.exact_match(root, "final", "sinkpair", {"balance": "balance"})
    verify_sink(costs, anchor, match)
    return {"anchor_build": costs, "anchor_control": anchor, "anchor_hashes": match}


def verify_sink(costs, anchor, match):
    keys = ["case-1-call07", "case-1-call02"]
    cohort(costs, key=keys, method=["ambient", "isolated"])
    cohort(anchor, key=keys)
    cohort(match, method=["balance"], job=["sinkpair"])
    if not (
        (costs[["ms", "stage_ms", "bytes"]] > 0).all().all()
        and costs.bytes.nunique() == 1
        and np.isfinite(costs[["ms", "stage_ms", "bytes"]]).all().all()
        and anchor.relative.between(0, 0.001).all()
        and anchor.mae.between(0, 2).all()
        and anchor.rmse.between(0, 0.1).all()
        and match[["pairs", "crop_equal", "full_comparable", "full_equal"]]
        .eq(8)
        .all()
        .all()
    ):
        raise ValueError("Anchor baseline or precision changed")


def projection_repeat(root):
    """Report a failed exactness test alongside timing, never as an exact kernel."""
    finished(root, "intra", thermal=True)
    by_method = pairing(root, "intra")
    clips = pd.DataFrame(panels.validated(root, "intra"))
    cohorts = clips.groupby(report.KEYS)
    if (
        len(clips) != 8
        or not cohorts.method.apply(lambda v: set(v) == {"groups", "within"}).all()
        or not cohorts.size().eq(2).all()
        or not cohorts.noise_sha.nunique().eq(1).all()
    ):
        raise ValueError("Missing projection control")
    by_method["pairs"] = len(cohorts)
    for field, name in [
        ("full_sha", "rgb_equal"),
        ("digest", "crop_equal"),
        ("latent_sha", "latent_equal"),
    ]:
        by_method[name] = cohorts[field].apply(lambda v: v.iloc[0] == v.iloc[1]).sum()
    return by_method


def joined_cache(root, job="joined"):
    """Check exact RGB and terminal state for one matched optimization."""
    options = {
        "joined": ("plain", "single"),
        "avtest": ("affine", "avrows"),
        "cachets": ("affine", "schedule"),
        "chan": ("affine", "channel"),
        "inactive": ("affine", "inactive"),
    }
    finished(root, job, thermal=True)
    clips = pd.DataFrame(panels.validated(root, job))
    inputs = [row["key"] for row in json.loads(panels.CASES.read_text())[:2]]
    cohort(
        clips,
        key=inputs,
        method=options[job],
        shift=[0, 8, 16, 24],
    )
    panels.rapid(root, job)
    report_rows = pairing(root, job)
    return report_rows.assign(matched=len(clips) // 2)


def inactive_counts(root):
    stats = pd.DataFrame(analyze.rows(root / "inactive", "channel.jsonl"))
    verify_inactive(stats)
    return stats


def verify_inactive(stats):
    cohort(stats, rep=range(4), case=[0, 1])
    if not (
        stats.project.eq(4096 * 128).all()
        and stats.gate.eq(4096 * 4097).all()
        and stats.omitted.eq(24).all()
        and stats.ordinary.eq(0).all()
    ):
        raise ValueError("Did not remove the verified inactive branch")


def verify_channels(x):
    cohort(x, rep=range(4), case=[0, 1])
    if not (
        x.fills.eq(1).all()
        and x.hits.eq(23).all()
        and x.bypass.eq(0).all()
        and x["size"].gt(0).all()
        and x["size"].nunique() == 1
    ):
        raise ValueError("Unexpected reference cache coverage")


def channel_counts(root):
    data = pd.DataFrame(analyze.rows(root / "chan", "channel.jsonl"))
    verify_channels(data)
    return data


def cache_counts(root):
    data = pd.DataFrame(analyze.rows(root / "cachets", "schedule.jsonl"))
    verify_schedule(data)
    return data


def verify_schedule(table):
    cohort(table, rep=range(4))
    if not (
        table.schedule_fills.eq(2).all()
        and table.schedule_bytes.gt(0).all()
        and table.schedule_bytes.nunique() == 1
        and table.schedule_changes.ge(0).all()
        and table.schedule_hits.ge(0).all()
        and (table.schedule_hits + table.schedule_fills + table.schedule_changes)
        .eq(48)
        .all()
    ):
        raise ValueError("Incomplete validation of schedule reuse")


def selected_cache(root):
    """Score each history mode relative to its own unshortened control."""
    finished(root, "select", thermal=True)
    data = pd.DataFrame(panels.validated(root, "select"))
    if not (
        len(data) == 12
        and data.groupby(report.KEYS)
        .method.apply(lambda v: sorted(v) == ["groups", "mixed", "plain"])
        .all()
        and data.groupby(report.KEYS).noise_sha.nunique().eq(1).all()
    ):
        raise ValueError("Incomplete selective history controls")
    fields = ["full_sha", "digest", "latent_sha"]
    ref = data[data.method == "groups"].set_index(report.KEYS)[fields]
    joined = data.join(ref, on=report.KEYS, rsuffix="_control", validate="many_to_one")
    result = pairing(root, "select")
    for col, name in zip(
        fields, ["rgb_equal", "crop_equal", "latent_equal"], strict=True
    ):
        same = joined[col].eq(joined[col + "_control"]).groupby(joined.method).sum()
        result[name] = result.method.map(same)
    return result.assign(pairs=len(ref))


GUARDS = (
    "guardx",
    "checkfinal",
    "checkcue",
    "checkscratch",
    "checkplain",
    "packguard",
    "lastguard",
)


def screening(root):
    """Pre-confirmation trials have no full-run thermal counter. Use for triage only."""
    p = analyze.rows(root / "probe", "probe.jsonl", "pairs")
    probes = pd.DataFrame(
        [
            {
                "key": r["case"],
                "tick": r["tick"],
                "mode": mode,
                "pass_id": int(k),
                "identical": v["layers_equal"],
                "max_k": v["max_error"][0],
                "max_v": v["max_error"][1],
            }
            for r in p
            for mode, h in r["history"].items()
            for k, v in h.items()
        ]
    )
    norm = json.loads((root / "normproof" / "values.json").read_text())["checks"]
    if len(norm) != 108 or any(r["changed"] for r in norm):
        raise ValueError("Inexact RMS experiment")
    scratch = finished(root, "checkscratch")
    if not (scratch["fast_continuations"] > 0 and scratch["restored_copies"] > 0):
        raise ValueError("Workspace must reuse and restore saved data")
    guards = pd.concat(
        [
            pd.DataFrame(analyze.rows(root / j, "guards.jsonl", "branches")).assign(
                job=j
            )
            for j in GUARDS
        ]
    )
    gcols = [
        "prefix_exact",
        "cancel_restored",
        "repeat_exact",
        "eager_exact",
        "foreign_rejected",
    ]
    if (
        len(guards) != len(GUARDS) * 4
        or not guards[gcols].all().all()
        or guards.groupby("key").job.nunique().min() != len(GUARDS)
        or guards.groupby("key")[["idle_sha", "tail_sha"]].nunique().max().max() != 1
    ):
        raise ValueError("Failed cursor invariants")
    checks = guards[["job", "key", "state_bytes", "context_bytes"] + gcols]
    usage = pd.DataFrame([{"job": "checkscratch", **scratch}])
    d = pd.DataFrame(json.loads((root / "diff1" / "diff.json").read_text()))
    arm = panels.validated(root, "first")
    if sorted(d[KEY].itertuples(index=False, name=None)) != sorted(
        tuple(r[k] for k in KEY) for r in arm if r["method"] != "checkpoint"
    ):
        raise ValueError("Missing pixel comparisons")
    return {
        "probe": probes,
        "guards": checks,
        "workspace": usage,
        "pixels": d.drop(columns="control"),
        "screen": pd.concat([pairing(root, k) for k in ("first", "matrix")]),
    }


def encoder_test(root):
    done = finished(root, "frontend", thermal=True)
    arms = done["methods"]
    required = ["stock", "mel", "sinc", "cached"]
    if arms != required + ["graph"] and not (
        arms == required and "graph" in done["failed"]
    ):
        raise ValueError("Unknown audio ablation")
    f = pd.DataFrame(analyze.rows(root / "frontend", "encoder.jsonl", "rows"))
    cohort(
        f,
        method=arms,
        case=[
            "zero",
            "past",
            "now",
            "ahead",
            "speech0",
            "speech13",
            "speech32",
            "speech48",
            "speech79",
        ],
        rep=range(12),
    )
    if (
        not np.isfinite(f[["ms", "error"]]).all().all()
        or not f.ms.gt(0).all()
        or not f.error.eq(0).eq(f.exact).all()
    ):
        raise ValueError("Bad timing or error")
    f["variant"] = np.where(
        f.case.eq("zero"),
        "blank",
        np.where(f.case.str.startswith("speech"), "speech", "one_sample"),
    )
    r = (
        f.groupby(["method", "variant"])
        .agg(
            n=("ms", "size"),
            p50=("ms", "median"),
            p95=("ms", lambda x: x.quantile(0.95)),
            exact=("exact", "sum"),
            worst=("error", "max"),
        )
        .reset_index()
    )
    return r


def pixel_checks(root, job):
    d = json.loads((root / job / "pixels.json").read_text())
    ok = sum(d["signatures"].values())
    if not 0 < ok == d["verified"] <= d["fused"] or any(
        type(x) is not bool for x in d["signatures"].values()
    ):
        raise ValueError("Missing pixel activation checks")
    return {
        "job": job,
        "layouts": len(d["signatures"]),
        "verified": ok,
        **{k: d.get(k, 0) for k in ("fused", "unsupported", "fallback")},
    }


def integrated(root, job):
    """Verify images, state and randomized within-geometry timing controls."""
    width = {"packed512": 512, "packed640": 640}[job]
    reference = "stack" if width == 512 else "wide6"
    control = "final" if width == 512 else job
    done = finished(root, job, thermal=True)
    spec = json.loads((root / job / "protocol.json").read_text())
    if (
        spec["width"] != width
        or spec["height"] * 4 != width * 3
        or spec["reuse_history"] != "single"
        or not all(
            spec.get(k)
            for k in (
                "prepared_audio",
                "group_rows",
                "fused_rms",
                "rotate",
                "normalized_text",
                "shared",
                "freeze_text",
                "affine",
                "workspace",
                "av_rows",
                "pixels",
                "cache_schedule",
            )
        )
        or done["eager"]
        or done["schedule_fills"] != 2
        or sum(done["schedule_" + key] for key in ("hits", "fills", "changes"))
        != done["replays"]
    ):
        raise ValueError("Mismatched cumulative benchmark")
    shots = pd.DataFrame(panels.validated(root, job))
    arms = ["native", "exact", "joint"]
    if width == 640:
        arms.append("checkpoint")
    keys = [x["key"] for x in json.loads(panels.CASES.read_text())]
    cohort(shots, key=keys, shift=[0, 8, 16, 24], method=arms)
    images = {
        name: pd.DataFrame(panels.validated(root, name)).set_index(KEY)
        for name in {reference, control, job}
    }
    flags = []
    for method, other, target in [
        ("exact", control, "checkpoint"),
        ("native", reference, "native"),
        ("joint", reference, "joint"),
    ]:
        a = images[job].xs(method, level="method").sort_index()
        b = images[other].xs(target, level="method").sort_index()
        cols = ["seed", "pause", "offset", "first_ticks", "noise_sha"]
        if not a[cols].equals(b[cols]):
            raise ValueError("Paired inputs or random states differ")
        flags.append(
            pd.DataFrame(
                {
                    "experiment": other,
                    "variant": target,
                    "method": method,
                    "pixels": a.full_sha.eq(b.full_sha),
                    "state": a.latent_sha.eq(b.latent_sha),
                    "noise": a.noise_sha.eq(b.noise_sha),
                }
            ).reset_index()
        )
    fixed = [
        "schedule_hits",
        "schedule_changes",
        "schedule_fills",
        "schedule_bytes",
        "audio_calls",
        "audio_bypassed",
        "silent_reuses",
        "fast_continuations",
        "replays",
    ]
    cache = {k: done[k] for k in fixed}
    if spec["cache_reference"]:
        data = pd.DataFrame(analyze.rows(root / job, "portrait_cache.jsonl"))
        cohort(data, key=keys, shift=[0, 8, 16, 24], method=["exact", "joint"])
        calls = (
            shots[shots.method.isin(["exact", "joint"])].set_index(KEY).ms.map(len) * 2
        )
        if not (
            data["size"].gt(0).all()
            and data.fills.eq(1).all()
            and (data.hits + data.fills + data.bypass).eq(data.calls).all()
            and data.set_index(KEY).calls.sort_index().equals(calls.sort_index())
        ):
            raise ValueError("Missing per-session projection statistics")
        cache.update({k: int(data[k].sum()) for k in ("hits", "fills", "bypass")})
        cache["reference_bytes"] = data["size"].max()
    return {
        "speed": pairing(root, job),
        "checks": pd.concat(flags).assign(job=job),
        "cache": pd.DataFrame([{**cache, **pixel_checks(root, job)}]),
    }


def integrated_tables(root):
    trials = [integrated(root, job) for job in ("packed512", "packed640")]
    return {
        "packed_render_" + key: pd.concat([run[key] for run in trials])
        for key in trials[0]
    }


def verify_integrated(timing, checks, caches):
    jobs = ["packed512", "packed640"]
    cohort(caches, job=jobs)
    cohort(
        checks,
        job=jobs,
        key=[f"case-{i}-{p}" for i in range(1, 5) for p in ("call02", "call07")],
        method=["native", "exact", "joint"],
        shift=[0, 8, 16, 24],
    )
    for job in jobs:
        methods = ["native", "exact", "joint"]
        if job == "packed640":
            methods.append("checkpoint")
        cohort(timing[timing.job == job], method=methods)
        refs = {"packed512": ("final", "stack"), "packed640": ("packed640", "wide6")}
        for row in checks[checks.job == job].itertuples():
            selected = row.method == "exact"
            if row.experiment != refs[job][0 if selected else 1] or row.variant != (
                "checkpoint" if selected else row.method
            ):
                raise ValueError("Wrong paired control")
    if (
        set(timing.job) != set(jobs)
        or not timing.blocks.eq(158).all()
        or not timing.p95.ge(timing.p50).all()
        or not checks[["noise", "pixels", "state"]].all().all()
        or not caches.schedule_fills.eq(2).all()
        or not caches.schedule_hits.gt(0).all()
        or not (caches.schedule_hits + caches.schedule_changes + caches.schedule_fills)
        .eq(caches.replays)
        .all()
        or not caches.silent_reuses.between(0, caches.audio_calls).all()
        or not caches.fast_continuations.gt(0).all()
        or not caches.fused.gt(0).all()
    ):
        raise ValueError("Cumulative renderer changed the controls or missed coverage")


def quarter_windows(root, *, fast=False, fill=False):
    """Treat a missed clock on any one of the four quarters as a late window."""
    proof = "qdproof" if fill else ("qproof" if fast else "quarterproof")
    job = "qfill" if fill else ("quarterfast" if fast else "quarter")
    target = (
        ["balance", "qLast", "qMix", "qDraft"]
        if fill
        else ["exact", "match", "balance"]
    )
    finished(root, job, thermal=True)
    stats = finished(root, proof)
    guards = pd.DataFrame(analyze.rows(root / proof, "parts.jsonl", "branches"))
    cases = [x["key"] for x in json.loads(panels.CASES.read_text())]
    cohort(guards, key=cases[:4], tick=[8, 16, 24])
    if not (
        guards.agreement.all()
        and guards.state_bytes.gt(0).all()
        and all(
            stats[v] > 0
            for v in ("fast_continuations", "restored_copies", "replays", "eager")
        )
    ):
        raise ValueError("Unproven quarter branch")
    clips, packets, seams = report.comparison(
        root,
        job,
        control="balance" if fill else ("exact" if fast else "checkpoint"),
        window=8,
    )
    times = report.timings(clips, packets, window=8).reset_index()
    cohort(
        clips,
        key=cases[:2],
        shift=[0, 8, 16, 24],
        method=target if fast or fill else ["checkpoint", "graph", *target],
    )
    if not (
        clips.same_rng.all()
        and clips.look_ms.eq(600).all()
        and times.blocks.eq(44).all()
        and packets.groupby("method").size().eq(176).all()
    ):
        raise ValueError("Unmatched quarter comparison")
    result = {
        "quarter_guards": guards.drop(columns=["prefix", "output"]),
        "quarter_clips": clips,
        "quarter_packets": packets,
        "quarter_seams": seams,
        "quarter_speed": times,
        "quarter_shape": articulation(root, job),
    }
    if fill:
        config = json.loads((root / proof / "protocol.json").read_text())
        match = panels.exact_match(root, "quarterfast", job, {"balance": "balance"})
        if not (
            config.get("draft")
            and config.get("quarters")
            and clips.same_state.all()
            and match.full_equal.eq(8).all()
        ):
            raise ValueError("Changed quarter conditioning or control")
        result["quarter_equality"] = match
        return {
            name.replace("quarter_", "qfill_"): value for name, value in result.items()
        }
    if not fast:
        return result
    baseline = pd.DataFrame(
        analyze.rows(root / "quarterproof", "parts.jsonl", "branches")
    )
    cohort(baseline, key=cases[:4], tick=[8, 16, 24])
    paired = guards.merge(baseline, on=["key", "tick"], validate="one_to_one")
    if (
        not paired.prefix_x.eq(paired.prefix_y).all()
        or not paired.output_x.eq(paired.output_y).all()
    ):
        raise ValueError("Quarter rollback lost exactness")
    result["quarter_equality"] = panels.exact_match(
        root, "quarter", job, {m: m for m in target}
    )
    return {
        name.replace("quarter_", "quarterfast_"): frame
        for name, frame in result.items()
    }
