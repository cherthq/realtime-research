"""An active-service comparison. Exclude idle spacing in every arm equally."""

import itertools
import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3 import panels, score_iqa, score_phonetic
from phase3.records.common import KEY, cohort, finished, pairing

from .general_report import measurements
from .published_grid import INTERVAL, JOBS, MOTION, RATE, REST, SHIFTS

SPLIT = "rastersplit"
PANELS = {"primary": SHIFTS[::2], "repeat": SHIFTS[1::2], "all": SHIFTS}
PAIR = ["key", "shift"]
ERRORS = [
    "missing",
    "false_open",
    "duration80",
    "active_miss",
    "first80",
    "last80",
    "no_closure",
]
BODY = ["head", "shoulder", "excursion"]


def records(root, job):
    path = root / job
    steps, arm = JOBS[job]
    q = json.loads((path / "protocol.json").read_text())
    info = json.loads((path / "conditions.json").read_text())
    known = json.loads((root / "confirm768" / "conditions.json").read_text())
    done = finished(root, job, thermal=True)
    ph = finished(root, "ph-" + job)
    iq = finished(root, "iq-" + job)
    sc = finished(root, job + "-sc")
    if not (
        (q["width"], q["height"]) == (768, 512)
        and tuple(q["shifts"]) == SHIFTS
        and q["cases"] == list(range(8))
        and q["seed_offset"] == 51889
        and q["native_steps"] == steps
        and q["methods"] == [arm]
        and q["period_ms"] == INTERVAL
        and q["rest_ms"] == REST
        and q["freeze_text"]
        and not q["swap_cues"]
        and not q["cue_cache"]
        and q["cache_schedule"]
        and q["prepared_audio"] == "graph"
        and done["clips"] == 32
        and not done["release"]
        and all(
            info[k] == known[k]
            for k in ("base_sha", "adapter_sha", "portrait_sha", "upstream_module_sha")
        )
        and sc == {"clips": 32, "common_grid": [512, 384], "pad_rows": 32}
        and ph["source"] == iq["job"] == job
        and ph["model"] == score_phonetic.MODEL
        and ph["weights"] == score_phonetic.WEIGHT
        and iq["weights"] == score_iqa.SHA
    ):
        raise ValueError(f"Changed timing or recording protocol in {job}")
    if job == SPLIT and (
        done["graphs"]["eager"]
        or done["interventions"]["bytes"] != 322 * 32 * 512 * 768 * 3
    ):
        raise ValueError("Missing split calls or changed readback size")
    pairing(root, job)
    return zip(
        panels.validated(root, job),
        rows(root / (job + "-sc"), "metrics.jsonl", "clips"),
        rows(root / ("ph-" + job), "speech.jsonl", "rows"),
        rows(root / ("iq-" + job), "technical.jsonl", "rows"),
        strict=True,
    )


def export(root):
    roster = {r["key"]: r for r in json.loads(panels.CASES.read_text())}
    rng, tracks, service = {}, [], []
    for job, (_, arm) in JOBS.items():
        n = 2 if job == SPLIT else 1
        for c, d, s, i in records(root, job):
            k, t = c["key"], c["shift"]
            r = roster[k]
            if not (
                all(c[a] == s[a] == i[a] for a in (*KEY, "digest"))
                and all(d[a] == v for a, v in c.items())
                and c["seed"] == r["seed"] + 51889
                and c["offset"] == r["offset"] + t
                and c["portrait"] == r["who"]
                and c["method"] == arm
                and c["pause"] == r["pause"]
                and c["cut"] == r["cut"]
                and c["noise_sha"] == rng.setdefault((k, t), c["noise_sha"])
                and len(i["musiq"]) == 8
                and len(c["ms"]) == 5 * n
                and c["first_ticks"] == 32 // n + 7
            ):
                raise ValueError("Inconsistent source, probe or service record")
            m = measurements(d, count_active=True)
            tracks.append(
                dict(
                    job=job,
                    key=k,
                    shift=t,
                    seed=c["seed"],
                    musiq=np.mean(i["musiq"]),
                    lag=s["lag_ms"],
                    distance=s["distance"],
                    **{
                        a: m[a]
                        for a in [
                            *ERRORS,
                            *BODY,
                            "quiet_n",
                            "above_ms",
                            "active_n",
                            "first_n",
                            "reference_n",
                            "flow_steps",
                            "head_lost",
                            "shoulder_lost",
                        ]
                    },
                )
            )
            for j in range(5):
                service.append(
                    {
                        "job": job,
                        "key": k,
                        "shift": t,
                        "block": j,
                        "front": c["ms"][n * j],
                        "back": c["ms"][n * j + 1] if n == 2 else 0.0,
                    }
                )
    return {
        "raster_scores": pd.DataFrame(tracks),
        "raster_times": pd.DataFrame(service),
    }


def rate_interval(d):
    """Exact resampling of four whole recordings. Do not sample frames."""
    means = d.groupby(d.key.str.split("-").str[1]).total.mean().to_numpy()
    if means.shape != (4,) or not np.isfinite(means).all() or min(means) <= 0:
        raise ValueError("Expected four positive recording means")
    take = np.array(list(itertools.product(range(4), repeat=4)))
    lo, hi = np.quantile(32000.0 / means[take].mean(1), [0.025, 0.975])
    return {
        "rate": 32000 / means.mean(),
        "lo": lo,
        "hi": hi,
        "worst_leave": 96000 / (means.sum() - means.min()),
    }


def compare(d, t):
    totals = t.assign(total=t.front + t.back)
    base = d[d.job == "raster4"].set_index(PAIR).sort_index()
    results = []
    for job, p in totals.groupby("job"):
        a = d[d.job == job].set_index(PAIR).sort_index()
        late = p.front.gt(640 if job == SPLIT else 1280).sum() + p.back.gt(640).sum()
        change = a[ERRORS].sum() - base[ERRORS].sum()
        motion = (a[BODY] / base[BODY]).median()
        tech = (a.musiq - base.musiq).median()
        lag = a.lag.abs().mean() - base.lag.abs().mean()
        quality = (
            change.le(0).all()
            and motion.between(0.9, 1.15).all()
            and tech >= -0.5
            and lag <= 20
            and a[["head_lost", "shoulder_lost"]]
            .sum()
            .le(base[["head_lost", "shoulder_lost"]].sum())
            .all()
        )
        results.append(
            dict(
                job=job,
                n=len(p),
                **rate_interval(p),
                p50=p.total.median(),
                p95=p.total.quantile(0.95),
                late=late,
                quality=quality,
                lag_change=lag,
                score_change=tech,
                **motion.to_dict(),
                **change.to_dict(),
            )
        )
    summary = pd.DataFrame(results).set_index("job")
    control = summary.drop(SPLIT)
    trial = summary.loc[SPLIT]
    timing = (
        trial.rate > RATE
        and trial.late == 0
        and control.p50.gt(trial.p50).all()
        and control.p95.gt(trial.p95).all()
    )
    summary["timing"] = summary.index.to_series().eq(SPLIT) & timing
    return summary


def check(load):
    d, t = load("raster_scores"), load("raster_times")
    cases = json.loads(panels.CASES.read_text())
    plan = {x["key"]: x["seed"] + 51889 for x in cases}
    layout = {"job": JOBS, "key": plan, "shift": SHIFTS}
    cohort(d, **layout)
    cohort(t, **layout, block=range(5))
    if not (
        np.isfinite(t[["front", "back"]]).all().all()
        and t.front.gt(0).all()
        and t.back.ge(0).all()
        and t.back.gt(0).eq(t.job == SPLIT).all()
        and d.seed.eq(d.key.map(plan)).all()
        and np.isfinite(d[[*BODY, *ERRORS, "lag", "musiq", "distance"]]).all().all()
        and d[BODY].gt(0).all().all()
        and d[ERRORS].ge(0).all().all()
        and d.lag.isin(range(-240, 241, 40)).all()
        and d.musiq.gt(0).all()
        and d["first80"].le(d.first_n).all()
        and d.last80.le(d.active_n).all()
        and d.active_miss.le(d.reference_n).all()
        and d.false_open.le(d.quiet_n).all()
        and d.duration80.le(d.above_ms).all()
        and d.groupby(PAIR)[
            ["first_n", "active_n", "quiet_n", "reference_n", "flow_steps"]
        ]
        .nunique()
        .eq(1)
        .all()
        .all()
    ):
        raise ValueError("Unmatched or nonfinite matched-grid data")
    return pd.concat(
        {
            name: compare(d[d["shift"].isin(shifts)], t[t["shift"].isin(shifts)])
            for name, shifts in PANELS.items()
        }
    )


def motion(load):
    """Sensitivity check on native tracking sites. Keep the first verdict."""
    from . import span_report

    data = load("raster_motion")
    return span_report.compare(
        data, source=MOTION, control=("raster4", "native"), phases=SHIFTS
    )
