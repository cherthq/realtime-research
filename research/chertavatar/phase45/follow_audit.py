"""Recompute comparisons from the small release tables without recordings or torch."""

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from . import (
    follow_clock,
    follow_display,
    follow_edges,
    follow_factor,
    follow_runlog,
    follow_scale,
    follow_source,
    follow_tracks,
)
from .evidence import need

DATA = Path(__file__).resolve().parents[1] / "evidence" / "phase45" / "follow"


def read(root, name):
    return pd.read_csv(root / (name + ".csv"))


def agree(frame, proof, index, tol=1e-6):
    def by_key(t):
        return t.set_index(index, verify_integrity=True).sort_index().sort_index(axis=1)

    pd.testing.assert_frame_equal(
        by_key(frame), by_key(proof), check_dtype=False, atol=tol, rtol=tol
    )


def clocks(root):
    t = read(root, "local_clock")
    need(
        len(t) == 108
        and np.allclose(
            t[follow_clock.STAGES].sum(axis=1), t.delay_ms, atol=0.001, rtol=0
        ),
        "Missing time",
    )
    fields = ["job", "mode", "name", "phase"]
    cols = fields + ["delay_ms", "gaps_ms", "annotated_lo", "annotated_hi"]
    old = read(root.parent, "turns")
    agree(t[cols], old[old.job.isin(["voice01", "voiceslot"])][cols], fields, 0.01)
    events = read(root, "offsets")
    need(
        len(events) == 1024
        and set(events.extra_ms) == {0, 80}
        and not events.duplicated([*follow_clock.KEY, "extra_ms"]).any(),
        "Duplicated schedules",
    )
    for key in [c for c in events if c.startswith("base_")]:
        need(
            events.groupby(follow_clock.KEY)[key].nunique().eq(1).all(),
            "Unstable control",
        )
    agree(
        pd.DataFrame(follow_clock.aggregate(events)),
        read(root, "slots"),
        ["stress", "case", "extra_ms"],
    )
    normal = events.query("stress=='normal' and extra_ms==0")
    need(
        len(normal) == 96
        and normal.saved.median() == 0
        and normal.saved.gt(0).sum() == 11,
        "Unexpected gate outcome",
    )
    need(
        (events.saved.gt(0) == events.reason.eq("assumed_checkpoint")).all(),
        "Unavailable state or uncounted chance",
    )
    print(
        "A",
        len(t),
        "local clocks,",
        len(events),
        "hypothetical switches. Gate F closed.",
    )


def forks(root):
    p = read(root, "prefix")
    real = p[~p.pilot]
    need(
        len(real) == 32
        and not real.duplicated(["portrait", "seed", "past"]).any()
        and set(real.portrait) == set(follow_tracks.PEOPLE),
        "Wrong forks",
    )
    need(
        p[["same_replay", "same_prefix", "same_midpoint", "different_rgb"]]
        .eq(True)
        .all()
        .all(),
        "Replay or midpoint disagreement",
    )
    for c in ["prefix", "midpoint"]:
        need(p[c].str.fullmatch(r"[0-9a-f]{64}").all(), "Malformed digest")
    t = read(root, "tracks")
    need(
        len(t) == 160
        and t.valid.eq(96).all()
        and not t.duplicated(["name", "mirror"]).any(),
        "Lost face",
    )
    agree(
        pd.DataFrame(follow_tracks.compare(t)),
        read(root, "fork_pairs"),
        ["portrait", "seed", "mirror"],
    )
    body = read(root, "fork_body")
    need(
        len(body) == 160
        and set(body.name) == set(t.name)
        and set(body.clock) == {"raw", "display"}
        and not body.duplicated(["name", "clock"]).any(),
        "Lost shoulders",
    )
    need(np.allclose(body.valid / (body.n - 2), body.coverage), "Body coverage")
    tags = read(root, "reopenings")
    quiet = t.query("arm=='split' and past==0 and future==0")
    need(set(tags.name) <= set(quiet.name), "Unexpected silent tag")
    for x in quiet.itertuples():
        col = "mirror_tick" if x.mirror else "original_tick"
        need(
            tags.loc[tags.name == x.name, col].count() == x.reopen96,
            "Reopening mismatch",
        )
    spells = read(root, "spells")
    flags = read(root, "eyelids").query("section=='fresh'")
    for row in flags.itertuples():
        x = spells[
            (spells.name == row.name)
            & (spells.stop > row.first)
            & (spells.start <= row.last)
        ]
        duration = (
            x.assign(n=x.stop - x.start)
            .groupby("mirror")
            .n.sum()
            .reindex([0, 1], fill_value=0)
        )
        need(
            duration.tolist() == [row.original, row.mirror]
            and duration.sum() - row.overlap == row.last + 1 - row.first,
            "Eye alignment drift",
        )
    need(
        (spells.stop - spells.start).sum() == (flags.original + flags.mirror).sum(),
        "Missing eye events",
    )
    g = read(root, "cross")
    need(len(g) == 128 and g.valid.eq(96).all(), "Incomplete seed cross")
    agree(
        pd.DataFrame(follow_factor.contrasts(g)),
        read(root, "variation"),
        ["portrait", "mirror", "metric"],
    )
    print(
        "B",
        len(real),
        "matched forks,",
        len(spells),
        "orientation-specific eyelid spells.",
    )


def factors(root):
    src = read(root, "sources")
    need(len(src) == 512, "Incomplete visual cross")
    agree(
        pd.DataFrame(follow_source.analyze(src)),
        read(root, "source_effects"),
        ["portrait", "mirror", "metric"],
    )
    old = read(root, "cross").rename(
        columns={"state_seed": "recent", "draw_seed": "draw"}
    )
    same = src[src.anchor == src.recent]
    idx = ["portrait", "recent", "draw", "mirror"]
    cols = [*idx, *follow_source.METRICS]
    agree(same[cols], old[cols], idx)
    print("B extension", len(same) // 2, "duplicated controls on both orientations.")


def color(root):
    checks = read(root, "color_verify")
    need(
        sum(checks.checked[checks.whole]) == 204
        and sum(checks.checked[~checks.whole]) == 209,
        "Incomplete color verification",
    )
    v = read(root, "color_transfer")
    need(
        len(v) == 43
        and v.blocks.between(0, 12).all()
        and v.ticks.between(0, 384).all(),
        "Incomplete color trials",
    )
    comp = v[(v.series != "regions04") & (v.component == "full")]
    need(
        len(comp) == 15
        and comp.query("arm in ['healthy','sham','control']").blocks.eq(0).all(),
        "Full swaps or controls disagreed",
    )
    need(comp.query("arm=='reverse'").blocks.eq(12).all(), "Reverse transfer mismatch")
    onset = read(root, "color_onset")
    need(
        onset.groupby("key").n.min().to_dict()
        == {"call04": 318 * 32, "call09": 235 * 32},
        "Gaps in raw roll",
    )
    match = read(root, "color_match").query(
        "area=='all' and clock=='raw' and test=='whole'"
    )
    need(match.n.sum() == 204 * 32, "Unmatched whole intervals")
    jumps = read(root, "transitions")
    need(
        len(jumps) == 33 * 8
        and not jumps.duplicated(
            ["boundary", "component", "arm", "mirror", "ticks"]
        ).any(),
        "Missing cut comparison",
    )
    partial = v[v.component.isin(["mean", "spatial"])]
    need(
        len(partial) == 18
        and not partial.duplicated(["boundary", "arm", "component"]).any(),
        "Component duplication",
    )
    expected = ((partial.component == "spatial") & (partial.arm == "reverse")) | (
        (partial.component == "mean") & (partial.arm == "healthy")
    )
    need(
        expected.sum() == 6
        and (partial.blocks.gt(0) == expected).all()
        and (partial.ticks.gt(0) == expected).all(),
        "Substitution outcome changed",
    )
    cut = jumps.query(
        "ticks==1 and (arm=='restart' or (component=='spatial' and arm=='healthy'))"
    ).pivot(index=["boundary", "mirror"], columns="arm", values="head_px")
    need(len(cut) == 6 and cut.healthy.gt(cut.restart).all(), "Check transition jumps")
    blocks = read(root, "color_blocks")
    need(
        len(blocks) == 204 and not blocks.duplicated(["portrait", "block"]).any(),
        "Unmatched RGB blocks",
    )
    for method in ("whole", "plain", "trim"):
        need(
            (
                blocks[method + "_hit"]
                == blocks[[method + "_full", method + "_center"]].max(axis=1).gt(0.005)
            ).all(),
            "Inconsistent maxima",
        )
    need(
        blocks.whole_hit.sum() == 0
        and blocks.plain_hit.sum() == 29
        and blocks.plain_hit.eq(blocks.trim_hit).all(),
        "Wrong block flag counts",
    )
    crops = (
        read(root, "color_crops")
        .rename(columns={"portrait": "key"})
        .merge(onset, on=["key", "area"], validate="1:1")
    )
    need(
        len(crops) == 3
        and crops.trigger.eq(crops["first"]).all()
        and crops.first_positive.lt(crops.trigger).all(),
        "Wrong crop events",
    )
    face = read(root, "face_color")
    need(
        len(face) == 90
        and not face.duplicated(["mask", "arm", "portrait", "start", "mirror"]).any()
        and face.paired.le(face.valid).all()
        and face.valid.le(face.n).all()
        and face.groupby(["mask", "portrait", "start", "mirror"])
        .paired.nunique()
        .eq(1)
        .all()
        and face.query("arm=='whole'").chroma_max.eq(0).all(),
        "Face probe alignment",
    )
    print(
        "C",
        len(v),
        "interventions and controls,",
        int(match.n.sum()),
        "matched whole frames.",
    )


def sizes(root):
    m = read(root, "size_manifest")
    need(
        len(m) == 4
        and m.states.eq(192).all()
        and set(m.seed) == set(follow_tracks.SEEDS),
        "Missing states",
    )
    t = read(root, "size_tracks")
    a = read(root, "size_aperture")
    need(len(t) == 384 and len(a) == 192, "Unbalanced coverage")
    idx = ["control", "test", "track", "metric"]
    agree(pd.DataFrame(follow_scale.estimate(t, a)), read(root, "scales"), idx, 2e-5)
    d = pd.concat([t, read(root, "display_tracks")], ignore_index=True)
    agree(
        pd.DataFrame(follow_display.compare(read(root, "display_proxy"), d)),
        read(root, "display_effects"),
        idx,
        2e-5,
    )
    print("D", int(m.states.sum()), "state matches and paired resampling effects.")


def brightness(root):
    t = read(root, "light_cycles")
    need(
        len(t) == 96
        and len(t[t.arm == "short512"]) == 64
        and t[["inside_med", "half_med", "block_med"]].ge(0).all().all(),
        "Incomplete luma clocks",
    )
    agree(
        pd.DataFrame(follow_edges.ranks(t)),
        read(root, "light_ranks"),
        ["portrait", "arm", "clock"],
    )
    events = read(root, "light_returns")
    curves = read(root, "light_profiles")
    keys = ["arm", "probe", "portrait", "seed"]
    mid = events.query("event=='midpoint'").set_index(keys, verify_integrity=True)
    edge = events.query("event=='boundary'").set_index(keys, verify_integrity=True)
    profiles = curves.set_index(keys, verify_integrity=True)
    need(
        len(mid) == len(edge) == 56
        and len(events) == 112
        and mid.matched.equals(edge.matched)
        and events.eligible.le(events.matched).all()
        and (events.positive + events.negative).le(events.matched).all()
        and events[["back1", "back3", "back7"]].le(events.eligible, axis=0).all().all(),
        "Unpaired luma jumps",
    )
    need(
        len(profiles) == 44
        and curves.brighter.le(curves.blocks).all()
        and curves.query("arm=='short512'").blocks.eq(23).all()
        and np.isfinite(curves[[f"p{i}" for i in range(32)]]).all().all()
        and edge.loc[profiles.index].matched.equals(profiles.blocks)
        and np.allclose(edge.loc[profiles.index].signed, profiles.p0, atol=1e-8),
        "Unmatched signed luma profiles",
    )
    raw = (
        t.query("clock=='raw' and arm=='short512'").assign(probe="all").set_index(keys)
    )
    jumps = edge.query("arm=='short512'").sort_index()
    need(
        len(jumps) == len(raw) == 32
        and jumps.matched.eq(23).all()
        and jumps.index.equals(raw.sort_index().index)
        and np.allclose(jumps.absolute, raw.sort_index().block_med, atol=1e-8),
        "Mismatched duration and cycle checks",
    )
    patches = read(root, "face_phase")
    need(
        len(patches) == 30
        and patches.paired.le(patches.n).all()
        and patches.query("arm=='whole'").light_vs_whole.eq(0).all(),
        "Unmatched sound phase",
    )
    print("Exploratory brightness", len(t), "source or display profiles.")


def runlog(root):
    with (root / "runs.csv").open(newline="") as f:
        jobs = list(csv.DictReader(f))
    total = follow_runlog.check(jobs)
    gpu = {r["job"] for r in jobs if r["runner"] == "gpu" and int(r["exit"]) == 0}
    expected = {
        "forks01",
        "forkwhole01",
        "cross01",
        "factor01",
        "color04",
        "color09",
        "early04",
        "wholecolor",
        "parts01",
        *(f"narrow{i}" for i in range(1, 5)),
    }
    need(gpu == expected, "Missing or unexpected GPU run")
    for row in jobs:
        need(
            bool(int(row["exit"])) != (len(row["complete_sha256"]) == 64),
            "Receipt mismatch",
        )
    print(
        "Ledger",
        len(jobs),
        "jobs including",
        sum(int(r["exit"]) != 0 for r in jobs),
        "failures. GPU seconds",
        total,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=DATA)
    args = p.parse_args()
    for test in (clocks, forks, factors, color, sizes, brightness, runlog):
        test(args.root)


if __name__ == "__main__":
    main()
