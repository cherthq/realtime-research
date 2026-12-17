"""Does the portrait correction transfer to eight other identities over 30.72 seconds?"""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort, finished

from .face_policy import TRIALS
from .natural import PORTRAITS
from .trajectory import REPEAT, STUDIES, roster

PEOPLE, N, SEED = TRIALS["fresh"]
JOB = "transfer10"
MODES = STUDIES[JOB]
KEY = ["key", "method"]


def controls(root, job=JOB):
    from . import rest

    modes = STUDIES[job]
    repeat = job == REPEAT
    react = job in ("quiet10", REPEAT)
    gate = job in ("rollgate", "guardseed")
    source = REPEAT if job == "guardseed" else "fresh"
    _, _, seed = roster(job)
    meta = json.loads((root / job / "protocol.json").read_text())
    base = json.loads((root / "fresh/protocol.json").read_text())
    result = finished(root, job, thermal=True)
    if (
        any(
            meta[k] != v
            for k, v in base.items()
            if k not in {"methods", "study", "swap_cues", "seed"}
        )
        or meta["study"] != job
        or meta["swap_cues"] == (react or gate)
        or (gate and meta["bands"] != [[16, 31], [28, 31]])
        or tuple(meta["arms"]) != modes
        or base["seed"] != SEED
        or meta["seed"] != seed
        or (not (react or gate) and (meta["radians"] != 0.3 or meta["radius"] != 3))
        or (react and (meta["change"] != rest.CHANGE or meta["level"] != rest.LEVEL))
        or result["graphs"]["eager"]
        or result["release"]
        or result["draws"]
        != ({} if (react or gate) else dict.fromkeys(modes, len(PEOPLE) * (N + 1) * 2))
    ):
        raise ValueError("Changed noise or renderer settings")
    current = pd.DataFrame(rows(root / job, "blocks.jsonl", "n")).rename(
        columns={"portrait": "key"}
    )
    cohort(current, key=PEOPLE, method=modes, i=range(N))
    check = pd.DataFrame(rows(root / source, "blocks.jsonl", "n")).rename(
        columns={"portrait": "key"}
    )

    def compare(t):
        return (
            t[t.method == "fixed"]
            .set_index(["key", "i"])
            .sort_index()[["noise", "sha", "latent", "sound"]]
        )

    prior, current_fixed = compare(check), compare(current)
    matched = prior.equals(current_fixed)
    if repeat:
        matched = prior.ne(current_fixed)[["noise", "sha", "latent"]].all().all()
    if not (
        matched
        and current.groupby(["key", "i"]).noise.nunique().eq(1).all()
        and current.groupby(["key", "i"])["rank"].nunique().eq(len(modes)).all()
        and current.silence.eq(current.i.between(8, 11)).all()
    ):
        raise ValueError("Unmatched reference trajectory or draws")
    guards = rows(root / job, "guards.jsonl")
    prev = {r["portrait"]: r for r in rows(root / source, "guards.jsonl")}
    first = current[current.i.eq(0)].set_index(KEY).sha
    if sorted(g["portrait"] for g in guards) != sorted(PEOPLE) or any(
        (g["initial"] != prev[g["portrait"]]["initial"]) != repeat
        or g["seed"] != seed + PEOPLE.index(g["portrait"])
        or any(first[g["portrait"], k] != g["proof"][k] for k in modes)
        for g in guards
    ):
        raise ValueError("Mismatch in warmup")
    current["total"] = current.front + current.back
    current["late"] = current[["front", "back"]].gt(640).sum(axis=1)
    return current[KEY + ["i", "rank", "front", "back", "total", "late"]]


def export(root, job=JOB):
    modes = STUDIES[job]
    prefix = {
        JOB: "travel",
        "quiet10": "act",
        REPEAT: "rep",
        "rollgate": "continuous",
        "guardseed": "replica",
    }[job]
    return readout(root, job, prefix, controls(root, job), modes)


def readout(root, job, prefix, timing, modes):
    geometry = pd.DataFrame(rows(root / (job + "-sc"), "tracks.jsonl", "frames"))
    appearance = pd.DataFrame(
        rows(root / (job + "-appearance"), "similarity.jsonl", "rows")
    )
    scores = pd.DataFrame(rows(root / ("iq-" + job), "technical.jsonl", "rows"))
    size = pd.DataFrame(rows(root / (job + "-view"), "gops.jsonl", "gops"))
    cohort(geometry, key=PEOPLE, method=modes, i=range(N), j=range(32))
    cohort(appearance, key=PEOPLE, method=modes, i=range(2 * N))
    cohort(size, key=PEOPLE, method=modes, i=range(0, N, 2))
    if not (
        geometry.silent.eq(geometry.i.between(8, 11)).all()
        and np.isfinite(appearance[["source", "initial"]]).all().all()
    ):
        raise ValueError("Unmatched trajectory labels")
    g = geometry.assign(tick=geometry.i * 32 + geometry.j).sort_values([*KEY, "tick"])
    track = []
    for (who, method), x in g.groupby(KEY):
        # Historical insert-based windows, retained for reproducibility. See
        # rhythm.py for the separate PCM-aligned analysis. Skip opening
        # optical flow from the warm image and do not bridge missed detections.
        idle = x.tick.between(264, 375)
        speaking = x.tick.ge(392) | x.tick.between(8, 247)
        y = x[x.tick > 0]
        faces = appearance[(appearance.key == who) & (appearance.method == method)]
        active = x.gap[speaking]
        track.append(
            {
                "key": who,
                "method": method,
                "transfer": who not in PORTRAITS,
                "head": y["head"].median(),
                "body": y.shoulder.median(),
                "head_n": y["head"].count(),
                "body_n": y.shoulder.count(),
                "mouth_n": x.gap.count(),
                "mouth": active.quantile(0.90) - active.quantile(0.10),
                "quiet_n": x.gap[idle].count(),
                "opens": x.gap[idle].gt(0.08).sum(),
                "restart": x.gap[x.tick.between(392, 423)].quantile(0.90),
                "step": x.light.diff().abs().quantile(0.95),
                "texture": y.detail.median(),
                "bg": y.bg.median(),
                "gaze": y.iris_offset.median(),
                "source": faces.source.mean(),
                "last": faces.source[faces.i >= 32].mean(),
                "opening": faces.initial.mean(),
                "seam": x.light.diff()
                .abs()[y.tick.mod(16).eq(0).reindex(x.index, fill_value=False)]
                .quantile(0.95),
            }
        )
    per_person = pd.DataFrame(track).merge(
        size.groupby(KEY, as_index=False).bytes.sum(), on=KEY, validate="1:1"
    )
    return {
        f"{prefix}_timing": timing,
        f"{prefix}_scores": scores,
        f"{prefix}_motion": per_person,
    }


def aligned(timing, scores, motion, modes, *, halves=True):
    cohort(timing, key=PEOPLE, method=modes, i=range(N))
    cohort(scores, key=PEOPLE, method=modes, i=[0, 8, 16], width=[512, 640])
    cohort(motion, key=PEOPLE, method=modes)
    clocks = ["front", "back"] if halves else ["total"]
    if not (
        np.isfinite(motion.drop(columns=KEY).to_numpy(float)).all()
        and motion.transfer.eq(~motion.key.isin(PORTRAITS)).all()
        and motion.opens.between(0, motion.quiet_n).all()
        and motion.quiet_n.between(1, 112).all()
        and motion.mouth_n.between(1, 32 * N).all()
        and motion[["body_n", "head_n"]].ge(1).all().all()
        and motion[["source", "last", "opening"]].abs().le(1.0001).all().all()
        and scores.n.eq(8).all()
        and scores.minimum.le(scores["mean"]).all()
        and np.allclose(timing[clocks].sum(axis=1), timing.total)
        and timing.late.eq(timing[clocks].gt(1280 / len(clocks)).sum(axis=1)).all()
        and timing[clocks].gt(0).all().all()
        and np.isfinite(timing[clocks]).all().all()
    ):
        raise ValueError("Invalid timing or measurement")
    result = motion.merge(
        scores.pivot_table(
            index=KEY, columns="width", values="mean", aggfunc="mean"
        ).rename(columns={512: "quality", 640: "large"}),
        on=KEY,
        validate="1:1",
    )
    rates = timing.groupby("method").agg(
        p50=("total", "median"),
        p95=("total", lambda x: x.quantile(0.95)),
        late=("late", "sum"),
    )
    return result, rates


def verify(timing, scores, motion):
    result, rates = aligned(timing, scores, motion, MODES)
    rows_out = []
    for transfer, g in result.groupby("transfer"):
        groups = {k: x.set_index("key").sort_index() for k, x in g.groupby("method")}
        p, b, d = (groups[k] for k in ("coarse", "fixed", "displaced"))
        rel = (
            p[
                [
                    "head",
                    "body",
                    "mouth",
                    "restart",
                    "step",
                    "texture",
                    "seam",
                    "bytes",
                    "bg",
                    "gaze",
                ]
            ]
            / b[
                [
                    "head",
                    "body",
                    "mouth",
                    "restart",
                    "step",
                    "texture",
                    "seam",
                    "bytes",
                    "bg",
                    "gaze",
                ]
            ]
        ).median()
        delta = p.quality - b.quality
        rows_out.append(
            {
                "transfer": transfer,
                "n": len(p),
                "technical": delta.median(),
                "wins": delta.gt(0).sum(),
                "larger": (p.large - b.large).median(),
                "versus_shift": (p.quality - d.quality).median(),
                "old": b.opens.sum(),
                "new": p.opens.sum(),
                "covered": p.quiet_n.sum(),
                "baseline_n": b.quiet_n.sum(),
                "missing_delta": b.mouth_n.sum() - p.mouth_n.sum(),
                "source": (p.source - b.source).median(),
                "last": (p["last"] - b["last"]).median(),
                "min_body": p.body_n.min(),
                **rel.to_dict(),
            }
        )
    report = pd.DataFrame(rows_out)
    a = report[report.transfer].iloc[0]
    ok = (
        a.technical >= 0.50
        and a.wins >= 6
        and a.larger > 0
        and a.versus_shift > 0
        and min(a.source, a["last"]) >= -0.005
        and a.new <= a.old
        and a.covered >= a.baseline_n
        and a.missing_delta <= 0
        and a.min_body >= 0.75 * (32 * N - 1)
        and all(0.9 <= a[k] <= 1.15 for k in ["mouth", "body", "head", "restart"])
        and max(a.step, a.seam, a.bytes) <= 1.05
        and a.texture >= 0.95
        and rates.loc["coarse", "p95"] <= 1.05 * rates.loc["fixed", "p95"]
        and not rates.loc["coarse", "late"]
    )
    return report, rates, bool(ok)
