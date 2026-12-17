"""Tie release gates to published response packets, not to the prompt count."""

import json

import pandas as pd

from phase1 import TH
from phase2.analyze import rows
from phase3.records.common import cohort

from . import clock_report, waiting
from .frontier import N
from .play_cue import ARMS
from .play_cue_score import visible

MODES = tuple(ARMS)
NORMAL = "speakturn"
CUT = "speakcut"
PHASES = range(0, 32, 4)


def export(root):
    d = clock_report.paired(root, MODES, [NORMAL], CUT)
    totals = []
    for job in NORMAL, CUT:
        stat = json.loads((root / job / "counters.json").read_text())
        if stat["thermal_us"] != {"HW": 0, "SW": 0} or set(stat["cues"]) != set(MODES):
            raise ValueError("Thermal intervention or incomplete cue report")
        for k, v in stat["cues"].items():
            totals.append({"job": job, "mode": k, **v})
    view = root / (NORMAL + "-view")
    g = pd.DataFrame(rows(view, "ticks.jsonl", "ticks")).rename(
        columns={"name": "case"}
    )
    mapping = {}
    for r in rows(root / NORMAL, "playback.jsonl", "turns"):
        key = (r["name"], r["phase"], r["mode"])
        if key in mapping or r["sent_samples"] != N[r["name"]] * 1920:
            raise ValueError("Expected one complete response per trial")
        mapping[key] = visible(r["packets"], r["sent_samples"])
    for key, group in g.groupby(waiting.PACKET):
        # PACKET also controls the regular and interruption comparisons.
        head = group.iloc[0]
        q = (head["case"], head.phase, head["mode"])
        if mapping.pop(q) != dict(zip(group.tick, group["sample"], strict=True)):
            raise ValueError("Missing or misplaced display ticks")
    if mapping:
        raise ValueError("Lost a whole turn")
    d.update(
        ticks=g,
        applications=pd.DataFrame(totals),
        views=pd.DataFrame(rows(view, "onset.jsonl", "rows")).rename(
            columns={"name": "case"}
        ),
    )
    return {"spoken_" + k: v for k, v in d.items()}


def aperture(g):
    keys = ["case", "phase", "sample"]
    if not (
        g.internal.le(g.quiet).all()
        and (g.active + g.quiet).le(1).all()
        and g[["active", "internal", "quiet"]].isin([0, 1]).all().all()
        and g.groupby(["case", "sample"])[["active", "quiet", "internal"]]
        .nunique()
        .eq(1)
        .all()
        .all()
        and not g.duplicated([*keys, "mode"]).any()
        and g.gap.between(0, 2).all()
        and g["sample"].ge(0).all()
        and g["sample"].lt(g.case.map(N)).all()
        and g.tick.mod(25).ne(24).all()
    ):
        raise ValueError("Unexpected energy class or duplicate aperture")
    times = g.groupby(waiting.PACKET, as_index=False).size()
    cohort(times, case=waiting.SOURCES, phase=PHASES, mode=MODES)
    all_modes = g.groupby(keys)["mode"].transform("size") == len(MODES)
    x = g[all_modes]
    cohort(
        x.groupby(waiting.PACKET, as_index=False).size(),
        case=waiting.SOURCES,
        phase=PHASES,
        mode=MODES,
    )
    results = []
    for mode, f in x.groupby("mode"):
        a = f.active.eq(1)
        q = f.quiet.eq(1)
        internal = f.internal.eq(1)
        opened = f.gap.gt(TH)
        results.append(
            {
                "mode": mode,
                "shown": int(g["mode"].eq(mode).sum()),
                "common": len(f),
                "active": int(a.sum()),
                "articulated": int((opened & a).sum()),
                "quiet": int(q.sum()),
                "open": int((q & opened).sum()),
                "internal": int(internal.sum()),
                "open_inside": int((internal & opened).sum()),
                "quiet_level": f.loc[q, "gap"].median(),
                "articulation": f.loc[a, "gap"].median(),
            }
        )
    return pd.DataFrame(results).set_index("mode")


def check(load, assess):
    def data(name):
        return load("spoken_" + name)

    turns = data("turns")
    cuts = data("cuts")
    apps = data("applications")
    cohort(apps, job=[NORMAL, CUT], mode=MODES)
    if not (
        apps.packets.gt(0).all()
        and apps.weight.between(0, 2 * apps.packets).all()
        and apps.loc[apps["mode"] == "joint7", "weight"].eq(0).all()
    ):
        raise ValueError("Wrong gate assignment or incompatible cue counts")
    assess(
        turns,
        cuts,
        data("sound"),
        data("movies"),
        data("source"),
        data("cut_source"),
        modes=MODES,
        jobs=(NORMAL,),
        stop_job=CUT,
    )
    print(apps.to_string(index=False))
    print(aperture(data("ticks")).round(6).to_string())
    print(
        turns.loc[turns.case != "search"]
        .groupby(["case", "mode"])[["answer_low", "answer_high"]]
        .quantile([0.5, 0.95])
        .round(2)
        .to_string()
    )
    views = data("views")
    for label in MODES[1:]:
        pair = ("joint7", label)
        stats = clock_report.quality(
            turns[turns["mode"].isin(pair)],
            views[views["mode"].isin(pair)],
            modes=pair,
            phases=PHASES,
        )
        print(label, stats.groupby("panel").passed.agg(["sum", "size"]).to_string())
