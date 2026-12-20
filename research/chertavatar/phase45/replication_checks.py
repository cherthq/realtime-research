"""Reconstruct follow-up decisions from the numeric evidence without a GPU."""

from functools import partial

import numpy as np
import pandas as pd

from . import (
    alignment_report,
    band_report,
    buffer_report,
    camera_report,
    challenge,
    chroma_report,
    coexist_report,
    prior_report,
    patch_report,
    pause_report,
    pipe_report,
    gamut_report,
    heap_report,
    cut_clock,
    detail_report,
    joint,
    long_compare,
    rowpack_report,
    shared_report,
    metronome,
    preview_report,
    repair_results,
    revision_report,
    scale_report,
    seed_report,
    size_check,
    sway_report,
    tail_report,
    trajectory_report,
    word_report,
)
from .checks import require
from .design import TRANSFER


def same(actual, expected, tol=2e-5):
    """Allow rounding of stored inputs (seven significant digits), keep all rows."""
    pd.testing.assert_frame_equal(
        pd.DataFrame(actual).reset_index(drop=True),
        pd.DataFrame(expected).reset_index(drop=True),
        check_dtype=False,
        atol=tol,
        rtol=tol,
    )


def read(root, name):
    return pd.read_csv(root / f"{name}.csv")


def clocks(get):
    gates = buffer_report.decision(get("buffer_setup"), get("buffer_clock"))
    require(all(gates.values()), "The accelerated RGB staging claim needs revision")
    matching = get("paced_half_matches")
    r = get("paced_half_packets")
    require(
        set(matching.width) == {512, 640}
        and len(matching) == 2
        and matching.n.eq(192).all()
        and matching[["rgb", "state"]].eq(192).all().all()
        and set(r.job) == {"pace512", "pacebank"}
        and r.slack.gt(0).all()
        and set(r.portrait) == set(TRANSFER)
        and len(r) == 768
        and set(r.side) == {"front", "back"},
        "Missing paced transfer",
    )
    same(metronome.summary(r), get("paced_half_service"))
    rebuilt, _ = scale_report.choose(get("contraction"))
    same(rebuilt, get("contraction_rank"))
    for name, fn, table in [
        ("revision", revision_report.rank, "revision_rank"),
        ("path", trajectory_report.decision, "path_decision"),
    ]:
        ticks = get(f"{name}_clock")
        require(ticks.blocks.eq(48).all() and ticks.misses.ge(0).all(), "Clock")
        same(fn(get(name), ticks), get(table))
    raw = get("revision_setup")
    require(
        raw.n.eq(48).all()
        and raw[raw.label == "plain"][["state", "rgb"]].eq(48).all().all(),
        "Wrong initial control",
    )


def preview(get):
    first = preview_report.choose(
        get("preview_early_results"), get("preview_early_clock")
    )
    same(first, get("preview_early_decision"))
    if first.selected.any():
        second = preview_report.choose(
            get("preview_late_results"),
            get("preview_late_clock"),
            first[first.selected].arm.iloc[0],
        )
        same(second, get("preview_late_decision"))


def frames(get):
    def panel(table, n):
        d = get(table)
        d["key"] = d.key.astype(int).astype(str).str.zfill(3)
        require(
            len(d) == 20 * n * d.method.nunique()
            and set(d.key) == {f"{i:03}" for i in range(61, 81)},
            f"Missing {table} arm",
        )
        return {k: g.set_index("key") if n == 1 else g for k, g in d.groupby("method")}

    camera = camera_report.summary(panel("camera_cases", 1), panel("camera_framing", 2))
    camera["eligible"] = camera_report.eligible(camera)
    same([camera], get("camera_gate"))
    # Earlier studies saved the split and mean-only results independently.
    f = panel("external_cases", 1)
    m = panel("band_cases", 1)
    require(
        set(m) == {"layout", "offset"} and set(f) == {"whole", "split", "few", "guard"},
        "Roster",
    )
    mv = get("band_movements")
    require(
        len(mv) == 180
        and not mv.duplicated(["method", "key", "lag"]).any()
        and set(mv.method) == {"layout", "offset", "guard"},
        "Missing movement",
    )
    # A mean-only reference and both spatial arms use the same shot positions.
    shots = panel("band_shots", 2)
    original = panel("external_framing", 2)
    out = band_report.summary({**f, **m}, {**original, **shots}, mv)
    same(out, get("band_summary"))
    return band_report.eligible(out)


def words(get, final=True):
    z = word_report.observations(get("word_intervals"))
    if final:
        require(
            set(z.job) == set(word_report.MAIN) | set(word_report.EXTRA),
            "Missing clock condition",
        )
    same(word_report.summary(z), get("word_clock"))
    same(word_report.compare(z), get("word_pairs"))
    if final:
        local = alignment_report.local(get("offset_raw"))
        ls, lp = alignment_report.effects(local)
        same(ls, get("offset_local"))
        same(lp, get("offset_effects"))
        joint = pd.DataFrame(alignment_report.triple(z))
        same(joint, get("offset_joint"))
        cases = get("external_cases")
        x = pd.concat(
            [cases[cases.method == "split"], get("offset_cases")], ignore_index=True
        )
        q = pd.DataFrame(alignment_report.quality(x, get("offset_movements")))
        same(q, get("offset_visuals"))
        vote = alignment_report.decision(
            q, get("word_clock"), pd.concat([get("word_pairs"), joint]), ls, lp
        )
        same(vote, get("offset_decision"))


def movement(get):
    setup = get("temporal_matches")
    require(
        set(setup.arm) == {"rplain", *("r" + k for k in sway_report.SWAY)}
        and setup.arm.is_unique
        and setup.blocks.eq(48).all()
        and setup.state.eq(48).all()
        and setup.rgb.eq(48).equals(setup.arm.isin(["rplain", "ridentity"])),
        "Motion controls",
    )
    same(sway_report.rank(get("temporal")), get("temporal_rank"))


def seeds(get):
    a = get("seed_setup")
    d = get("seed_panel")
    require(
        set(a.seed) == set(d.seed) == set(seed_report.SEEDS)
        and set(d.arm)
        == set(a.label)
        == {item[0] for item in seed_report.TREATMENTS.values()}
        and a.n.eq(192).all()
        and len(a) == 16
        and not a.duplicated(["seed", "label"]).any()
        and set(d.portrait) == set(TRANSFER)
        and d.groupby(["track", "arm", "seed"]).size().eq(8).all()
        and not d.duplicated(["track", "arm", "seed", "portrait"]).any(),
        "Changed seed panel",
    )
    same(seed_report.compare(d), get("seed_effects"))


def repairs(get):
    p = get("repair_person")
    r = get("repair_checks")
    keys = ["side", "future", "mirror", "mode"]
    require(
        len(p) == 8 * len(r)
        and set(p.portrait) == set(TRANSFER)
        and p.groupby(keys).portrait.nunique().eq(8).all()
        and r.cases.eq(96).all()
        and not r.duplicated(keys).any()
        and not p.duplicated([*keys, "portrait"]).any(),
        "Missing cuts",
    )
    for side, modes in repair_results.TRIALS.items():
        h = r[r.side == side]
        require(
            len(h) == 4 * len(modes) and set(h["mode"]) == set(modes), "Missing method"
        )
        for row in h.itertuples():
            b = p[
                (p.side == side) & (p.future == row.future) & (p.mirror == row.mirror)
            ]
            a = b[b["mode"] == row.mode].set_index("portrait")
            base = b[b["mode"] == "full"].set_index("portrait")
            m, lo, hi = repair_results.matched(a.mae / base.mae)
            np.testing.assert_allclose(
                [
                    m,
                    lo,
                    hi,
                    (a.open_ms - base.open_ms).median(),
                    (a["head"] / base["head"]).median(),
                    (a.mouth / base.mouth).median(),
                    a.coverage.min(),
                ],
                [
                    row.ratio,
                    row.lo,
                    row.hi,
                    row.open_ms,
                    row.head_ratio,
                    row.mouth_ratio,
                    row.min_rate,
                ],
                rtol=2e-5,
                atol=1.1e-3,
            )


def limits(get):
    initial = preview_report.choose(
        get("limit_early_results"), get("limit_early_clock"), limits=True
    )
    same(initial, get("limit_early_decision"))
    require(initial.selected.sum() == 1, "No selected candidate")
    later = preview_report.choose(
        get("limit_late_results"),
        get("limit_late_clock"),
        initial[initial.selected].arm.iloc[0],
        limits=True,
    )
    same(later, get("limit_late_decision"))


def catalog(get):
    same(rowpack_report.analysis(get("pack_rounds")), get("pack_decision"))
    data = get("pack_packets")
    require(
        set(data.arm) == {"rgb640", "stridedev", "pacebank", "stridebank"}, "Roster"
    )
    same(list(rowpack_report.evaluate(data)), get("pack_clock"), tol=2e-4)


def dual(get):
    match = get("shared_matches")
    clock = get("shared_packets")
    require(
        match.case.is_unique
        and "short" in set(match.case)
        and match.n.eq(match.exact).all()
        and set(clock.case) == set(match.case),
        "Missing two-stream comparisons",
    )
    for r in match.itertuples():
        block = clock[clock.case == r.case]
        require(
            len(block) == r.n and block.late.sum() == r.late, "Missing dual end times"
        )
    same(list(shared_report.summary(clock)), get("shared_costs"), tol=2e-4)


def cancellations(get):
    info = get("cut_arms")
    require(
        list(info.setting) == list(cut_clock.SCHEDULES)
        and info.matched.eq(1152).all()
        and info.peak_gib.gt(0).all(),
        "Missing cancellation controls",
    )
    q = get("cut_pairs")
    for prefix in ("one_", "three_"):
        np.testing.assert_allclose(
            q[prefix + "total"],
            q[prefix + "packet"] + q[prefix + "repair"],
            atol=0.0021,
        )
    same(list(cut_clock.summarize(q)), get("cut_costs"), tol=2e-4)


def acoustic(get):
    q = get("prior_matches")
    ref = q[q.label.eq("plain")]
    require(
        set(q.label) == {"control", "plain", "away", "earlier", "near", "fullmean"}
        and len(q) == 6
        and q[["cue", "profile", "n"]].eq(48).all().all()
        and len(ref) == 1
        and ref[["rgb", "state"]].eq(48).all().all(),
        "Missing or changed original acoustic track",
    )
    same(
        prior_report.summarize(get("prior_windows"), get("prior")),
        get("prior_decision"),
    )


def coexist(get):
    trace = get("coexist_packets")
    proof = get("coexist_matches")
    require(
        not proof.test.duplicated().any()
        and set(proof.test) == set(trace.test)
        and "pilot" in set(proof.test),
        "Missing pilot",
    )
    for test, x in trace.groupby("test"):
        d = proof[proof.test.eq(test)].iloc[0]
        require(
            d.n == len(x)
            and d.late == x.late.sum()
            and d.exact == x.part.ne("front").sum(),
            "Mixed owner summary differs",
        )
    same(list(coexist_report.summary(trace)), get("coexist_costs"))


def collections(get):
    records, cost = heap_report.analyze(
        get("heap_packets"), get("heap_events"), get("heap_matches")
    )
    same(records, get("heap_summary"))
    same(cost, get("heap_parts"))


def tail(get):
    records = get("heap_summary")
    require(
        records.policy.tolist() == ["observe", "sweep", "freeze", "freeze", "observe"]
        and records.gate.tolist()
        == ["explore", "freeze", "confirm", "confirm", "explore"],
        "Mechanism not replicated",
    )
    packets = get("tail_packets")
    s = tail_report.summary(
        packets, get("tail_events"), long=packets.job.eq("sinklong").any()
    )
    same(s, get("tail_times"))
    d = list(tail_report.review(s))
    require(bool(d[0]["eligible"]) == (len(d) == 2), "Check the expansion rule")
    same(d, get("tail_effect"))


def sink(get):
    trace = get("sink_packets")
    panel = trace[trace.job != "sinklong"]
    checks = pd.DataFrame(pipe_report.study(panel))
    extended = pipe_report.qualify(checks)
    require(extended == trace.job.eq("sinklong").any(), "Unexpected long control")
    same(list(pipe_report.study(trace, long=extended)), get("sink_service"))


def picture_size(get):
    same(
        list(pause_report.compare(get("pause_raw"), get("detail_cases"))),
        get("pause_metrics"),
    )
    x = get("detail_exact")
    require(
        len(x) == 3
        and set(x.arm) == {"small", "trim", "large"}
        and x.openings.eq(8).all()
        and x[["blocks", "state"]].eq(192).all().all()
        and x[x.arm.ne("trim")].rgb.eq(192).all(),
        "Unverified picture comparisons",
    )
    d = get("detail_cases")
    t = pd.DataFrame(detail_report.summarize(d))
    same(t, get("detail_metrics"))
    same(list(detail_report.decide(d, t)), get("detail_decision"))


def sustained(get):
    runs = get("long_arms")
    require(
        len(runs) == 24
        and runs.frames.eq(45024).all()
        and not runs.duplicated(["arm", "key"]).any()
        and set(runs.arm) == set(long_compare.ARMS)
        and set(zip(runs.key, runs.seed, runs.group, strict=True))
        == set(long_compare.PANEL),
        "Incomplete long replication",
    )
    track = get("long_aperture")
    group = ["key", "comparison", "section", "flip"]
    require(
        len(track) == 8 * 3 * 2 * 2 * 4
        and not track.duplicated([*group, "arm"]).any()
        and track.groupby(group).arm.nunique().eq(2).all()
        and track.groupby(group).paired.nunique().eq(1).all()
        and track.paired.le(track.n).all()
        and (track.low_fraction.between(0, 1)).all(),
        "Missing paired eye clocks",
    )
    same(long_compare.estimates(get("long_displacement")), get("long_ratios"))


def interaction(get):
    t = get("joint_words")
    same(pd.DataFrame(word_report.summary(t)), get("joint_clock"))
    p = get("joint_paired")
    same(pd.DataFrame(joint.speech(t)), p)
    g = get("joint_openings")
    require(
        len(g) == 20
        and g.n.sum() == 1648
        and g.same.ge(g.before).all()
        and g.same.le(g.n).all(),
        "Unverified pre-correction hashes",
    )
    same(
        joint.decision(
            get("joint_visuals"),
            get("joint_motion"),
            p,
            get("joint_clock"),
            get("joint_face"),
        ),
        get("joint_decision"),
    )


def further(get):
    frames = get("challenge_records")
    same(list(challenge.counts(frames)), get("challenge_rates"))
    same(
        list(challenge.effects(get("challenge_movement"), get("challenge_face"))),
        get("challenge_effects"),
    )
    p = get("challenge_proof")
    require(
        tuple(p.key) == tuple(TRANSFER)
        and p.n.eq(challenge.N).all()
        and p.method.eq("weak").all()
        and p.untouched.between(0, challenge.N).all(),
        "Incomplete mixed challenge",
    )


def size_repeat(get):
    scores = get("size_manifest")
    require(
        tuple(scores.seed) == tuple(size_check.SEEDS)
        and scores.blocks.eq(192).all()
        and scores.matched.eq(192).all()
        and scores.portraits.eq(8).all()
        and scores.tracked.between(0, 32).all(),
        "Missing size control",
    )
    same(
        list(
            size_check.effects(
                get("seed_panel"), get("size_panel"), get("size_opening")
            )
        ),
        get("size_effects"),
    )


def color(get):
    same(list(chroma_report.combine(get("chroma_areas"))), get("chroma_costs"))
    same(list(patch_report.compact(get("patch_cycles"))), get("patch_local"))
    windows, flags, selected = gamut_report.analyze(get("gamut_early_blocks"))
    same(windows, get("gamut_early_windows"))
    same(flags, get("gamut_early_gates"))
    return selected


def audit(root):
    get = partial(read, root)
    clocks(get)
    preview(get)
    frames(get)
    words(get)
    movement(get)
    seeds(get)
    repairs(get)
    limits(get)
    catalog(get)
    dual(get)
    cancellations(get)
    sustained(get)
    interaction(get)
    further(get)
    acoustic(get)
    coexist(get)
    sink(get)
    collections(get)
    tail(get)
    picture_size(get)
    size_repeat(get)
    require(color(get) is None, "Late audit required for surviving color rule")
    print(
        "Verified follow-up clocks, quality controls, timing shifts, cuts and seed comparisons"
    )
