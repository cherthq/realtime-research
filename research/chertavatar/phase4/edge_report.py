"""Cross-fitted end correction. Recompute decisions from per-phase evidence."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records import decoder
from phase3.records.common import cohort, finished

from .edge import ARMS, LABELS, RIDGE

SPLITS = ("reference", "reference2")
CONTROLS = ("window", "match")
DIMS = ["key", "method", "tick"]


def export(root):
    job = "eofit"
    path = root / job
    done = finished(root, job, thermal=True)
    cfg = json.loads((path / "protocol.json").read_text())
    split = {g: decoder.decoder_design(g)[0] for g in SPLITS}
    if not (
        cfg["methods"] == list(ARMS)
        and cfg["groups"] == split
        and cfg["ridge"] == RIDGE
        and cfg["blocks"] == 6
        and done["controls"] == 16
        and done["targets"] == 8
    ):
        raise ValueError("Different cross-fit design")
    fit = pd.DataFrame(rows(path, "weights.jsonl"))
    cohort(fit, job=SPLITS, groups=[16])
    if not all(set(x) == set(LABELS) for x in fit.hashes) or len(
        {v for x in fit.hashes for v in x.values()}
    ) != 2 * len(LABELS):
        raise ValueError("Missing or duplicate fitted matrices")
    target = pd.DataFrame(rows(path, "paths.jsonl"))
    curve = pd.DataFrame(rows(path, "reference.jsonl", "rows"))
    clock = pd.DataFrame(rows(path, "cost.jsonl"))
    subjects = [name for names in split.values() for name in names]
    cohort(target, key=subjects)
    cohort(curve, key=subjects, method=ARMS, tick=range(192))
    cohort(clock, key=subjects, method=ARMS)
    if (
        target.sha.nunique() != 8
        or not target.intervals.map(
            lambda v: (
                len(v) == 12
                and all(
                    (a == 0 and b in (16, 32)) if j % 2 == 0 else (a, b) == (16, 32)
                    for j, (a, b) in enumerate(v)
                )
            )
        ).all()
    ):
        raise ValueError("Truncated activation capture")
    if (
        curve.groupby(["key", "tick"]).true_motion.nunique() != 1
    ).any() or not np.isfinite(curve.select_dtypes("number")).all().all():
        raise ValueError("Different offline references")
    pieces = []
    for held, src in zip(SPLITS, reversed(SPLITS), strict=True):
        keys = split[held]
        if set(keys).intersection(split[src]):
            raise ValueError("Leaked portrait")
        other = root / held
        if cfg["pcm"] != json.loads((other / "protocol.json").read_text())["pcm"]:
            raise ValueError("Different waveform")
        before = pd.DataFrame(rows(other, "paths.jsonl"))
        clip = target[target.key.isin(keys)].set_index("key")
        pd.testing.assert_frame_equal(
            clip[["latent", "reference"]].sort_index(),
            before.set_index("key").sort_index(),
            check_exact=True,
        )
        record = pd.DataFrame(rows(other, "cost.jsonl"))
        ok = record[record.method.isin(CONTROLS)].set_index(DIMS[:2]).sort_index()
        cur = (
            clock[clock.key.isin(keys) & clock.method.isin(CONTROLS)]
            .set_index(DIMS[:2])
            .sort_index()
        )
        if not ok["hash"].equals(cur["hash"]) or not clip.raw.sort_index().equals(
            ok.xs("window", level="method")["hash"]
        ):
            raise ValueError("Changed baseline")
        d = curve[curve.key.isin(keys) & curve.tick.between(32, 159)].copy()
        d["phase"] = d.tick % 32
        d = (
            d.drop(columns="tick")
            .groupby(["key", "method", "phase"])
            .mean()
            .reset_index()
        )
        orig = decoder.continuity(root, held)
        ref = orig[orig.method.isin(CONTROLS)].drop(columns=["job", "ms"])
        pd.testing.assert_frame_equal(
            ref.sort_values(["key", "method", "phase"]).reset_index(drop=True),
            d[d.method.isin(CONTROLS)].reset_index(drop=True),
            check_exact=True,
        )
        pieces.append(
            d.merge(
                clock[["key", "method", "ms"]], on=["key", "method"], validate="m:1"
            ).assign(job=held)
        )
    return {
        "edge": pd.concat(pieces, ignore_index=True),
        "edge_fit": fit.drop(columns="hashes"),
    }


def summarize(data, fit):
    cohort(fit, job=SPLITS, groups=[16])
    if not (
        fit.bytes.gt(0).all()
        and fit.ms.gt(0).all()
        and np.isfinite(fit.ms).all()
        and set(data.job) == set(SPLITS)
    ):
        raise ValueError("Mismatched calibration")
    tables = []
    for held in SPLITS:
        d = data[data.job.eq(held)]
        cohort(d, key=decoder.decoder_design(held)[0], phase=range(32), method=ARMS)
        if not (
            d.groupby(["key", "method"]).ms.nunique().eq(1).all()
            and d.ms.gt(0).all()
            and np.isfinite(d.select_dtypes("number")).all().all()
            and d.groupby(["key", "phase"]).true_motion.nunique().eq(1).all()
        ):
            raise ValueError("Invalid paired reference")
        idx = ["key", "method"]
        per = d.groupby(idx)[
            ["luma", "temporal", "center", "true_motion", "move", "edges", "ms"]
        ].mean()
        for label, phases in {
            "join": [0],
            "next6": range(1, 7),
            "end8": range(24, 32),
            "start": [24],
            "mid": [16],
        }.items():
            per[label] = d[d.phase.isin(phases)].groupby(idx).temporal.mean()
        aggregate = per.groupby(level="method").mean()
        control = per.xs("window", level="method")
        cmp = aggregate.loc["window"]
        scores = []
        for name, r in aggregate.iterrows():
            item = per.xs(name, level="method")
            wins = int(
                ((item.luma < control.luma) & (item.temporal < control.temporal)).sum()
            )
            gains = 1 - r.temporal / cmp.temporal
            ratio = r.ms / cmp.ms
            passed = (
                wins == 4
                and gains >= 0.05
                and r.center < cmp.center
                and r["join"] < cmp["join"]
                and r.move >= 0.95 * r.true_motion
                and ratio <= 1.05
            )
            scores.append(
                {
                    "job": held,
                    "method": name,
                    **r.to_dict(),
                    "wins": wins,
                    "gain": gains,
                    "cost": ratio,
                    "qualified": bool(passed),
                }
            )
        tables.extend(scores)
    return pd.DataFrame(tables)
