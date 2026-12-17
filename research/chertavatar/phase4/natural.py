"""Report all arms, partition by source status and apply the stated screens."""

import numpy as np
import pandas as pd

from phase3 import panels, speech_report
from phase3 import quiet_metrics as qm
from phase3.records import speech
from phase3.records.common import KEY, cohort
from phase3.regions import DECREASE, TRANSITION

from .phaseangle import CASES, RESTART

OFFSETS = list(RESTART)
CUES = ("joint0", "jointCue", *TRANSITION)
PORTRAITS = ("call02", "call07")


def short(root, job="mouthmap"):
    tracks, cost = speech.comparison_panel(root, job, "joint0")
    shapes = speech.articulation(root, job)
    av = speech_report.trial(root, job)
    control = speech.lip_transfer(root, job, "joint0")

    def original(where):
        all_rows = pd.DataFrame(panels.validated(root, where))
        return all_rows[all_rows.method.isin(CUES[:2])].set_index(KEY).sort_index()

    reference = original("recheck")
    fresh = original(job)
    checks = ["digest", "full_sha", "noise_sha", "latent_sha", "seed", "offset"]
    if not reference[checks].equals(fresh[checks]):
        raise ValueError("Earlier mixed-interval treatment did not reproduce")
    cols = [
        *KEY,
        "stress",
        "head",
        "shoulder",
        "excursion",
        "missing",
        "miss",
        "false_open",
        "quiet_n",
        "word_mae",
        "missed_active",
        "no_closure",
        "absolute",
        "signed",
        "luma_step_p95",
    ]
    data = tracks[cols].merge(
        shapes[KEY + ["center", "sides", "zero", "observed"]], on=KEY, validate="1:1"
    )
    data = data.merge(
        av[KEY + ["windows", "lag_ms", "distance"]], on=KEY, validate="1:1"
    )
    if len(data) != len(tracks):
        raise ValueError("Unknown shape or phonetic input")
    return {"short": data, "short_speed": cost, "repeat": control}


def release(root):
    """Repeat the spatial control before comparing a weaker cue."""
    d = short(root, "releasecue")

    def former(job):
        c = pd.DataFrame(panels.validated(root, job))
        ids = ["digest", "full_sha", "noise_sha", "latent_sha", "seed", "offset"]
        return c[c.method == "mouthCue"].set_index(KEY)[ids].sort_index()

    if not former("releasecue").equals(former("mouthmap")):
        raise ValueError("Failed to reproduce spatial control")
    return {"ease_" + k: v for k, v in d.items()}


def check_release(data, speed, proof):
    return short_summary(data, speed, proof, DECREASE)


def pauses(root, jobs=("aimrest", "aimrest2"), arms=qm.FOCUS):
    tables = [
        qm.analyze(root, job, src, arms)
        for job, src in zip(jobs, ("longface", "marathon"), strict=True)
    ]
    return {
        "pause_" + k: pd.concat(
            [d[j + "_" + k] for d, j in zip(tables, jobs, strict=True)]
        )
        for k in ("behavior", "cost")
    }


def short_summary(data, speed, proof, methods=CUES):
    cohort(data, method=methods, shift=OFFSETS, key=CASES)
    cohort(speed, method=methods)
    cohort(proof, shift=OFFSETS, key=CASES)
    primary = ~data.stress
    if not (
        primary.eq(data.key.str.startswith("case-1-")).all()
        and data.false_open.between(0, data.quiet_n).all()
        and data.observed.between(19, 20).all()
        and data.windows.gt(0).all()
        and data.lag_ms.abs().le(240).all()
        and data.lag_ms.mod(40).eq(0).all()
        and proof[["pixels", "latent", "full"]].all().all()
        and proof.idle.sum() == 90
        and proof.lead.sum() == 20
        and proof[["onset", "quiet", "speaking"]].sum().sum() == 320
        and speed.blocks.eq(160).all()
        and speed.p95.ge(speed.p50).all()
    ):
        raise ValueError("Changed audio grid, control or rendering design")
    summary = (
        data.assign(offset=data.lag_ms.abs())
        .groupby(["stress", "method"])
        .agg(
            n=("key", "size"),
            opened=("false_open", "sum"),
            quiet=("quiet_n", "sum"),
            missed=("missed_active", "sum"),
            unclosed=("no_closure", "sum"),
            missing=("missing", "sum"),
            early=("absolute", "mean"),
            word=("word_mae", "median"),
            shape=("center", "median"),
            sync=("offset", "mean"),
            zero=("distance", "mean"),
            head=("head", "median"),
            shoulder=("shoulder", "median"),
            excursion=("excursion", "median"),
            brightness=("luma_step_p95", "median"),
        )
        .reset_index()
        .merge(speed[["method", "late", "p95"]], on="method", validate="m:1")
    )
    if not np.isfinite(summary.drop(columns=["method", "stress"])).all().all():
        raise ValueError("Undefined mixed-speech measure")
    decisions = []
    for stress, table in summary.groupby("stress"):
        indexed = table.set_index("method")
        b = indexed.loc["joint0"]
        full = indexed.loc["jointCue"]
        if not indexed.quiet.eq(b.quiet).all():
            raise ValueError("Quiet labels must use the same reference")
        for method, r in indexed.iterrows():
            decisions.append(
                {
                    "stress": stress,
                    "method": method,
                    "silent": 2 * r.opened <= b.opened
                    and (r.opened - full.opened) * 100 <= b.quiet,
                    "active": r.missed <= b.missed
                    and r.unclosed <= b.unclosed
                    and r.missing <= b.missing,
                    "shape_ok": max(r.word / b.word, r["shape"] / b["shape"]) <= 1.05,
                    "motion": all(
                        0.9 <= r[k] / b[k] <= 1.15
                        for k in ("head", "shoulder", "excursion")
                    ),
                    "sync_ok": r.sync <= b.sync + 5.000001,
                    "deadlines": not r.late and r.p95 <= 1.05 * b.p95,
                }
            )
    return summary.merge(
        pd.DataFrame(decisions), on=["stress", "method"], validate="1:1"
    )


def long_summary(data, speed, methods=qm.FOCUS):
    cohort(data, key=PORTRAITS, method=methods, panel=qm.INTERVALS)
    cohort(speed, key=PORTRAITS, method=methods)
    if not (
        data.n.eq(data.panel.map(qm.SIZE)).all()
        and data.iris_n.between(0, data.n).all()
        and data.opened.between(0, data.detected).all()
        and speed.n.eq(48).all()
        and speed.p95.ge(speed.p50).all()
        and speed.active[speed.method == "balance"].eq(0).all()
    ):
        raise ValueError("Incomplete long-pause comparison")
    keys = ["key", "method"]
    late = data[data.panel == "late"][
        keys
        + [
            "n",
            "detected",
            "opened",
            "change",
            "head",
            "shoulder",
            "iris",
            "iris95",
            "iris_n",
            "pose",
        ]
    ]
    restart = data[data.panel == "restart"][keys + ["excursion"]]
    table = late.merge(restart, on=keys, validate="1:1").merge(
        speed[keys + ["p95", "late", "active"]], on=keys, validate="1:1"
    )
    if not np.isfinite(table.drop(columns=keys)).all().all():
        raise ValueError("Missing quiet measurements")
    decisions = []
    for key, df in table.groupby("key"):
        base = df.set_index("method").loc["balance"]
        for r in df.itertuples():
            decisions.append(
                {
                    "key": key,
                    "method": r.method,
                    "silent": 4 * r.opened <= base.opened
                    and r.change <= base.change
                    and r.detected >= base.detected,
                    "motion": all(
                        0.85 <= getattr(r, k) / base[k] <= 1.20
                        for k in ("head", "shoulder")
                    ),
                    "restart": r.excursion >= 0.9 * base.excursion,
                    "gaze": r.iris_n >= 0.85 * r.n
                    and all(
                        getattr(r, k) <= 1.10 * base[k]
                        for k in ("iris", "iris95", "pose")
                    ),
                    "deadlines": not r.late and r.p95 <= 1.05 * base.p95,
                }
            )
    return table.merge(pd.DataFrame(decisions), on=keys, validate="1:1")


def feedback(root):
    from .feedback import ARMS, RULES

    studies = []
    for job, prior, origin in [
        ("pulseidle", "aimrest", "longface"),
        ("pulseidle2", "aimrest2", "marathon"),
    ]:
        d = qm.analyze(root, job, origin, ARMS, conditional=tuple(RULES))
        controls = []
        for place in (prior, job):
            x = pd.DataFrame(qm.rows(root / place, "blocks.jsonl", "n"))
            cols = ["sha", "noise", "latent"]
            controls.append(
                x[x.method.isin(("balance", "nearRest"))]
                .set_index(["method", "i"])[cols]
                .sort_index()
            )
            if place == job:
                base = x[x.method == "balance"].set_index("i")[cols]
                for name in RULES:
                    g = x[x.method == name].set_index("i").sort_index()
                    clean = g.active.cumsum() == 0
                    if not g.loc[clean, cols].equals(base.loc[clean, cols]):
                        raise ValueError("A branch changed before its first action")
        if not controls[0].equals(controls[1]):
            raise ValueError("A continuous listener control diverged")
        studies.append({k: d[job + "_" + k] for k in ("behavior", "cost")})
    return {"pulse_" + k: pd.concat([d[k] for d in studies]) for k in studies[0]}


def check_feedback(data, speed):
    from .feedback import ARMS

    result = long_summary(data, speed, ARMS)
    if not (
        result.active.between(0, 37).all()
        and result[result.method.eq("nearRest")].active.eq(37).all()
        and result[result.method.eq("period")].active.eq(10).all()
    ):
        raise ValueError("Wrong intervention schedule")
    return result
