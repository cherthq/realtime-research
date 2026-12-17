"""Unsplit worker controls. The student adapter and step change are coupled."""

import json
from unittest.mock import patch

import numpy as np
import pandas as pd

from phase1 import TH
from phase2.analyze import rows
from phase3 import panels, report, speech_report
from phase3.records import speech
from phase3.records.common import KEY, cohort, finished

from . import efficiency, episodes
from .natural import CASES, OFFSETS
from .studies import ARMS

JOBS = ("origin4", "origin2")
SPLIT = ("joint", "tailRamp", "band28", "hold28")
LABEL = ["job", "method"]
SOURCE = ["key", "shift"]


def validate_roster(rows_in, reference, window):
    control = [r for r in reference if r["method"] == "joint"]
    cohort(pd.DataFrame(control), key=CASES, shift=OFFSETS)
    cohort(pd.DataFrame(rows_in), key=CASES, shift=OFFSETS, method=ARMS[JOBS[0]])
    compare = {(r["key"], r["shift"]): r for r in control}
    if window != 32 or any(r["first_ticks"] != 23 for r in control):
        raise ValueError("Need matched 32+7 and 16+7 audio windows")
    for x in rows_in:
        y = compare[(x["key"], x["shift"])]
        if (
            any(
                x[k] != y[k]
                for k in (
                    "seed",
                    "offset",
                    "pause",
                    "cut",
                    "portrait",
                    "stress",
                    "reference",
                )
            )
            or x["first_ticks"] != window + 7
            or len(x["ms"]) * window != len(y["ms"]) * 16
        ):
            raise ValueError("A different source, context, seed or clip duration")


def reference_arm(root, job):
    spec = json.loads((root / job / "protocol.json").read_text())
    if (
        job not in JOBS
        or spec["native_steps"] != int(job[-1])
        or spec["seed_offset"] != 86203
        or spec["period_ms"] != 1280
        or spec["width"] != 512
        or spec["height"] != 384
        or finished(root, job)["thermal_us"] != {"HW": 0, "SW": 0}
    ):
        raise ValueError("Unmatched unsplit control")
    a = panels.validated(root, job)
    if any(x["first_ticks"] != 39 for x in a):
        raise ValueError("Native control used a shorter chunk")
    scores = rows(root / (job + "-sc"), "metrics.jsonl", "clips")
    validate_roster(scores, rows(root / "cuelast-sc", "metrics.jsonl", "clips"), 32)
    data, packets, bounds = report.comparison(root, job, control="native")
    with patch.dict(speech_report.CHECKS, {job: ARMS[job]}):
        av = speech_report.trial(root, job)
    vals = efficiency.merge(
        data,
        bounds,
        speech.articulation(root, job),
        av,
        efficiency.technical(root, job),
    )
    speed = (
        report.timings(data, packets).reset_index().drop(columns=["back50", "back95"])
    )
    return vals.assign(job=job), speed.assign(job=job)


def export(root):
    values, costs = zip(*(reference_arm(root, job) for job in JOBS), strict=True)
    return {
        "origin_cases": pd.concat(values, ignore_index=True),
        "origin_speed": pd.concat(costs, ignore_index=True),
        "origin_runs": episodes.export(root, JOBS)["open_runs"],
    }


def attach(d, s, runs, split, split_speed, split_runs):
    for table in (d, s, runs):
        if (
            set(table.job) != set(JOBS)
            or table.isna().any().any()
            or not np.isfinite(table.select_dtypes("number")).all().all()
        ):
            raise ValueError("Empty or incomplete native timing comparison")
    for job in JOBS:
        cohort(d[d.job == job], key=CASES, shift=OFFSETS, method=ARMS[job])
        cohort(
            runs[runs.job == job],
            key=CASES,
            shift=OFFSETS,
            method=ARMS[job],
            threshold=episodes.CUTS,
        )
        cohort(s[s.job == job], method=ARMS[job])

    def take(t):
        return t[(t.job == "cuelast") & t.method.isin(SPLIT)]

    def join(a, b):
        return pd.concat([a, take(b)[a.columns]], ignore_index=True)

    both = join(d, split)
    cost = join(s, split_speed)
    obs = join(runs, split_runs)
    if len(both) != 32 * 8 or len(cost) != 8 or len(obs) != 32 * 8 * len(episodes.CUTS):
        raise ValueError("Partial native/split roster")
    index = KEY + ["job"]
    spans = obs.pivot(index=index, columns="threshold", values="long_ms")
    spans.columns = ["t" + str(round(1000 * q)) for q in spans.columns]
    base = obs[obs.threshold == TH].set_index(index)
    if not (
        both.set_index(index)
        .sort_index()["false_open"]
        .eq(base.sort_index().false_open)
        .all()
        and both.groupby(SOURCE)[["stress", "quiet_n"]].nunique().eq(1).all().all()
        and base.groupby(SOURCE)[["available", "active_n"]].nunique().eq(1).all().all()
        and cost.blocks.nunique() == 1
        and cost.p50.le(cost.p95).all()
        and cost.p50.gt(0).all()
        and cost.front95.gt(0).all()
        and spans.ge(0).all().all()
        and base.suppressed.between(0, base.active_n).all()
        and base.long_ms.le(base.above_ms).all()
    ):
        raise ValueError("Inconsistent episode screen or work units")
    result = both.merge(
        spans.join(base[["available", "active_n", "suppressed", "late_word"]]),
        on=index,
        validate="1:1",
    )
    return result, cost


def compare(load):
    df, cost = attach(
        *(
            load(k)
            for k in (
                "origin_cases",
                "origin_speed",
                "origin_runs",
                "screen_cases",
                "screen_speed",
                "open_runs",
            )
        )
    )
    df["abs_lag"] = df.lag_ms.abs()
    df["source"] = df.key.str.split("-").str[1]
    totals = [
        "false_open",
        "missed_active",
        "suppressed",
        "no_closure",
        "missing",
        "t50",
        "t65",
        "t80",
        "t95",
        "t110",
    ]
    mean = ["abs_lag", "distance", "technical", "larger"]
    median = [
        "head",
        "shoulder",
        "excursion",
        "word_mae",
        "late_word",
        "luma_step_p95",
        "max9",
        "detail",
    ]
    agg = {
        **dict.fromkeys(totals, "sum"),
        **dict.fromkeys(mean, "mean"),
        **dict.fromkeys(median, "median"),
    }
    return (
        df.groupby(LABEL).agg(agg).join(cost.set_index(LABEL)),
        df.groupby([*LABEL, "stress"]).agg(agg),
        df.groupby([*LABEL, "source"]).agg(agg),
    )
