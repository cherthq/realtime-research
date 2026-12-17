"""Matched comparisons that change a stream input or remove decoder stages."""

from unittest.mock import patch

import numpy as np
import pandas as pd

from phase1 import TH
from phase3 import panels, report, speech_report
from phase3.records import speech
from phase3.records.common import KEY, cohort, finished, pairing

from . import efficiency, episodes, span_report
from .isolate import EXTRA, METHODS
from .natural import CASES
from .studies import ARMS

ISOLATE = "striplight"


def panel(root, job, looks, *, control="cuelast"):
    methods = ARMS[job]
    meta = finished(root, job, thermal=True)
    clips = pd.DataFrame(panels.validated(root, job))
    if meta["clips"] != len(clips):
        raise ValueError("Partial trial")
    fields = [
        "key",
        "shift",
        "digest",
        "full_sha",
        "noise_sha",
        "latent_sha",
        "seed",
        "offset",
        "pause",
    ]

    def reference(df):
        return df.loc[df.method == "joint", fields].set_index(KEY[:2]).sort_index()

    if not reference(clips).equals(
        reference(pd.DataFrame(panels.validated(root, control)))
    ):
        raise ValueError("Renderer did not reproduce unchanged pictures")
    cost = pairing(root, job)
    if set(looks) != set(methods):
        raise ValueError("Missing conditioning option")
    data, _, bounds = report.comparison(root, job, control="joint", looks=looks)
    with patch.dict(speech_report.CHECKS, {job: methods}):
        av = speech_report.trial(root, job)
    samples = efficiency.merge(
        data,
        bounds,
        speech.articulation(root, job),
        av,
        efficiency.technical(root, job),
    )
    return {
        job + "_cases": samples.assign(job=job),
        job + "_speed": cost,
        job + "_pauses": episodes.export(root, (job,))["open_runs"],
    }


def export(root, job=ISOLATE):
    if job == "bodydose":
        looks = {k: 7 + n for k, n in EXTRA.items()}
        expected = {
            k: ({"7": 322} if v == 7 else {"7": 161, str(v): 161})
            for k, v in looks.items()
        }
    else:
        future = {ISOLATE: "fullInput", "bodyfill": "fullCue"}[job]
        looks = {k: 23 if k == future else 7 for k in ARMS[job]}
        expected = {
            k: {"23": 161 if v == 23 else 0, "7": 161 if v == 23 else 322}
            for k, v in looks.items()
        }
    q = panel(root, job, looks)
    labels = finished(root, job)["interventions"]
    if labels != expected:
        raise ValueError("Unexpected number of conditioned packets")
    q[job + "_span"] = span_report.export(
        root, job_name=job + "span", source={job: ARMS[job]}
    )
    return q


def received_export(root, job="bodykeys"):
    from .observed import LAYERS

    if job not in ("bodytext", "bodykeys"):
        raise ValueError("Unknown torso attention experiment")
    methods = ARMS[job]
    data = panel(root, job, dict.fromkeys(methods, 7))
    trace = finished(root, job)["interventions"]
    if tuple(trace["layers"]) != LAYERS or trace["calls"] != dict.fromkeys(methods, 33):
        raise ValueError("Incomplete torso key trial")
    if job == "bodytext":
        counts = trace["plays"]
        if (
            set(counts) != set(methods)
            or len({tuple(row) for row in counts.values()}) != 1
            or any(
                len(row) != 3 or min(row) < 1 or sum(row) != 322
                for row in counts.values()
            )
        ):
            raise ValueError("Prompt traces differ between treatments")
    data[job + "_span"] = span_report.export(
        root, job_name=job + "span", source={job: methods}
    )
    return data


def band_export(root):
    job = "bodyband"
    methods = ARMS[job]
    d = panel(root, job, dict.fromkeys(methods, 7))
    counts = finished(root, job)["interventions"]
    if (
        set(counts) != set(methods)
        or len({tuple(v) for v in counts.values()}) != 1
        or any(a + b != 161 or c != 161 or b == 0 for a, c, b in counts.values())
    ):
        raise ValueError("Missing decoder band interventions")
    d[job + "_span"] = span_report.export(
        root, job_name=job + "span", source={job: methods}
    )
    return d


def harmonic_export(root):
    from .harmonic import SCHEDULE

    job = "harmonic"
    d = panel(root, job, dict.fromkeys(SCHEDULE, 7))
    if finished(root, job)["interventions"] != {
        k: ([0, 0] if k == "joint" else [161, 161]) for k in SCHEDULE
    }:
        raise ValueError("Unexpected number of denoiser changes")
    d["harmonic_span"] = span_report.export(
        root, job_name="harmonicspan", source={job: tuple(SCHEDULE)}
    )
    return d


def read(load, job):
    d, t, o = (load(job + "_" + key) for key in ("cases", "speed", "pauses"))
    methods = ARMS[job]
    phases = efficiency.shifts(job)
    cohort(d, key=CASES, method=methods, shift=phases)
    cohort(t, method=methods)
    episodes.inspect(o, d, job, methods=methods, phases=phases)
    if not (
        set(d.job) == set(t.job) == set(o.job) == {job}
        and d.same_rng.all()
        and d.observed.between(19, 20).all()
        and t.p50.gt(0).all()
        and t.p95.ge(t.p50).all()
        and t.late.ge(0).all()
        and t.max_ms.gt(640).eq(t.late.gt(0)).all()
        and np.isfinite(d.select_dtypes(include="number")).all().all()
        and np.isfinite(t.select_dtypes(include="number")).all().all()
    ):
        raise ValueError("Inconsistent cost or paired scene")
    sample = o.loc[o.threshold == TH, KEY + ["long_ms", "suppressed", "late_word"]]
    return d.merge(sample, on=KEY, validate="1:1").assign(
        abs_lag=lambda q: q.lag_ms.abs()
    ), t.set_index("method")


def screens(samples):
    """Require screened and stress groups to clear each comparison independently."""
    result = []
    for stress, p in samples.groupby("stress"):
        base = p[p.method == "joint"].set_index(KEY[:2]).sort_index()
        for m, g in p.groupby("method"):
            d = g.set_index(KEY[:2]).sort_index()
            lower = ["word_mae", "late_word", "center", "max9", "luma_step_p95"]
            counts = [
                "missed_active",
                "suppressed",
                "no_closure",
                "missing",
                "false_open",
                "long_ms",
            ]
            mv = ["head", "shoulder", "excursion"]
            motion = d[mv].median() / base[mv].median()
            result.append(
                {
                    "method": m,
                    "stress": stress,
                    "speech": d[counts].sum().le(base[counts].sum()).all()
                    and d[lower[:3]].median().le(base[lower[:3]].median() * 1.05).all(),
                    "appearance": d[lower[3:]]
                    .median()
                    .le(base[lower[3:]].median() * 1.05)
                    .all()
                    and d.max9.max() <= 1.05 * base.max9.max()
                    and d.detail.median() >= 0.95 * base.detail.median()
                    and (d[["technical", "larger"]] - base[["technical", "larger"]])
                    .median()
                    .ge(-0.5)
                    .all(),
                    "movement": motion.between(0.9, 1.15).all(),
                    "sync": d.abs_lag.mean() <= base.abs_lag.mean() + 5
                    and d.distance.mean() <= base.distance.mean() * 1.02,
                }
            )
    return pd.DataFrame(result).set_index(["method", "stress"])


def compare(load):
    d, t = read(load, ISOLATE)
    if (
        not t.blocks.eq(160).all()
        or not d.loc[d.method != "fullInput", "same_state"].all()
    ):
        raise ValueError("A decoder intervention affected denoiser state")
    return matched(d, t, load, ISOLATE)


def matched(d, t, load, job):
    raw = load(job + "_span")
    _, speed = span_report.compare(raw, source={job: ARMS[job]}, control=(job, "joint"))
    status = screens(d).groupby(level="method").all()
    recommended = (
        (speed.calibrated & speed.norm.ge(1.15) & speed.higher.ge(24))
        .groupby(level="method")
        .all()
    )
    s = d.groupby("method").agg(
        active=("missed_active", "sum"),
        ending=("suppressed", "sum"),
        long=("long_ms", "sum"),
        step=("luma_step_p95", "median"),
        seam=("max9", "median"),
        shoulder=("shoulder", "median"),
        head=("head", "median"),
        word=("word_mae", "median"),
        sync_ms=("abs_lag", "mean"),
        technical=("technical", "mean"),
    )
    s = s.join(t[["p50", "p95", "late"]]).join(status).assign(recovery=recommended)
    return s, speed


def reference(load):
    data = pd.concat([load("motion_span"), load("striplight_span")], ignore_index=True)
    return span_report.compare(
        data,
        source={**span_report.SOURCE, ISOLATE: METHODS},
        control=("origin2", "adaptive"),
    )[1]


def harmonics(load, job="harmonic"):
    if job not in (
        "harmonic",
        "bodyfill",
        "bodydose",
        "bodykeys",
        "bodytext",
        "bodyband",
    ):
        raise ValueError("Unknown movement comparison")
    d, t = read(load, job)
    if not t.blocks.eq(160).all():
        raise ValueError("Incomplete motion test")
    table, speed = matched(d, t, load, job)
    table["runtime"] = table.late.eq(0) & table.p95.le(table.loc["joint", "p95"] * 1.03)
    flags = ["speech", "appearance", "sync", "runtime", "recovery"]
    if job in ("bodykeys", "bodytext", "bodyband"):
        if job == "bodyband" and not d.same_state.all():
            raise ValueError("Decoder treatment reached the denoiser state")
        ref = load("screen_speed")
        dispatch = ref.loc[ref.job.eq("cuelast") & ref.method.eq("joint"), "p95"].item()
        table["runtime"] &= table.p95.le(1.03 * dispatch)
        comparison, targets = {
            "bodykeys": ("aboveRead", ("bodyRead", "frontRead")),
            "bodytext": ("talkAbove", ("talkBody", "talkQuiet", "talkOnset")),
            "bodyband": ("bandAbove", ("bandBody", "bandRaw")),
        }[job]
        cmp = speed.loc[(job, comparison), "norm"]
        table["spatial"] = False
        for arm in targets:
            table.loc[arm, "spatial"] = speed.loc[(job, arm), "norm"].gt(cmp).all()
        flags.append("spatial")
    elif job == "harmonic":
        table["spatial"] = False
        for arm, placebo in (("lastPair", "lastAbove"), ("shiftPair", "shiftAbove")):
            diff = speed.loc[(job, arm), "norm"] - speed.loc[(job, placebo), "norm"]
            table.loc[arm, "spatial"] = diff.gt(0).all()
        flags.append("spatial")
    elif job == "bodydose":
        # Quality alone cannot qualify a later dispatch.
        table["extra_ms"] = [40 * EXTRA[m] for m in table.index]
    else:
        table["causal"] = table.index != "fullCue"
        flags.append("causal")
    mouth = d.groupby(["method", "stress"])[["head", "excursion"]].median()
    table["stable"] = (
        (mouth / mouth.loc["joint"])
        .groupby(level="method")
        .agg(lambda r: r.between(0.90, 1.15).all())
        .all(axis=1)
    )
    table["passes"] = table[[*flags, "stable"]].all(axis=1)
    if job == "bodydose":
        table = table.rename(columns={"passes": "picture_screen"})
    return table, speed
