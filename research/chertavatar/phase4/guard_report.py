"""Test the four-block exit cue across two random starts of one recorded conversation."""

import pandas as pd

from phase2.analyze import rows

from . import lineage_report as lr
from . import repeated_report as rr
from . import trajectory_report as tr

REPEAT = "guardseed"
JOBS = {rr.JOB: "continuous", REPEAT: "replica"}


def export(root):
    t = rr.export(root, REPEAT)
    t["repeat_alignment"] = pd.DataFrame(
        rows(root / (REPEAT + "-sync"), "alignment.jsonl", "rows")
    ).assign(job=REPEAT)
    return t


def check(load):
    baseline = load("long_alignment")
    align = lr.alignment(
        pd.concat(
            [baseline.loc[baseline.job.eq(rr.JOB)], load("repeat_alignment")],
            ignore_index=True,
        ),
        jobs=JOBS,
    )
    comp = []
    for job, prefix in JOBS.items():
        frames, scores, motion, d = (
            load(prefix + "_" + suffix)
            for suffix in ("timing", "scores", "motion", "coded")
        )
        _, gate, levels = rr.results(frames, scores, motion, d)
        v, _ = tr.aligned(frames, scores, motion, rr.MODES)
        target = v.loc[v.transfer, "key"].unique()
        if len(target) != 8:
            raise ValueError("Expected both development and transfer recordings")
        timing = align[
            align.job.eq(job)
            & align.key.isin(target)
            & align.method.isin(["fixed", "hold28"])
        ]
        whole = timing[timing.panel.eq("whole")].groupby("method")
        lag = whole.offset.mean()
        distance = whole.distance.mean()
        calibrated = (
            timing.hit.eq(timing.shifts).all() and whole.wrong.mean().min() >= 0.90
        )
        delta = lag.hold28 - lag.fixed
        change = distance.hold28 / distance.fixed - 1.0
        for panel in rr.PANELS:
            effects = d[
                d.threshold.eq(0.08) & d.key.isin(target) & d.panel.eq(panel)
            ].pivot(index="key", columns="method", values="long")
            wins = effects.fixed - effects.hold28
            normal = effects.fixed.sum()
            denom = normal - effects.fixed
            if normal <= 0 or denom.min() <= 0:
                raise ValueError("The baseline depends on one or fewer portraits")
            row = levels[
                levels.panel.eq(panel)
                & levels.threshold.eq(0.08)
                & levels.method.eq("hold28")
            ].iloc[0]
            comp.append(
                {
                    "job": job,
                    "panel": panel,
                    "old": normal,
                    "new": effects.hold28.sum(),
                    "gain": wins.sum() / normal,
                    "better": (wins > 0).sum(),
                    "worse": (wins < 0).sum(),
                    "minimum": ((wins.sum() - wins) / denom).min(),
                    "miss": row.miss_delta,
                    "first": row["first"],
                    "last": row["last"],
                    "screen": gate.at["hold28", "pass_all"],
                    "lag": delta,
                    "distance": change,
                    "calibrated": calibrated,
                    "synced": delta <= 20 and change <= 0.02,
                }
            )
    summary = pd.DataFrame(comp)
    qualified = (
        summary[["screen", "calibrated", "synced"]].all().all()
        and summary.groupby("panel")["last"].sum().le(0).all()
    )
    return summary, bool(qualified)
