"""Exactness, preparation, per-stage and total elapsed checks."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort

from . import combined_report as cr
from .decode_graph import ARMS

JOB = "capture768"


def export(root):
    proof, timing = cr.read(root, JOB)
    stats = json.loads((root / JOB / "complete.json").read_text())
    meta = stats["interventions"]["recorded"]
    prep = pd.DataFrame(rows(root / JOB, "preflight.jsonl"))
    return {
        "decode_proof": proof,
        "decode_timing": timing,
        "decode_meta": pd.DataFrame([{**meta, **stats["memory"]}]),
        "decode_setup": prep,
    }


def check(load):
    proof, d, prep, meta = (
        load("decode_" + x) for x in ("proof", "timing", "setup", "meta")
    )
    full = cr.audit(proof, d, methods=ARMS, repeat=True)
    cohort(prep, key=proof.key.unique(), method=ARMS, shift=cr.HELD)
    times = prep[["collect_ms", "freeze_ms", "objects"]]
    if not (
        prep.automatic.eq(True).all()
        and prep.objects.gt(0).all()
        and np.isfinite(times).all().all()
        and times.ge(0).all().all()
        and len(meta) == 1
        and np.isfinite(meta).all().all()
        and meta.build_ms.gt(0).all()
        and meta.reserved.ge(meta.allocated).all()
        and meta.allocated.ge(d.allocated.max()).all()
        and meta.initial.eq(33).all()
        and meta.early.gt(0).all()
        and meta.silent_pairs.ge(0).all()
        and meta.silent_pairs.mod(1).eq(0).all()
        and (meta.early + meta.silent_pairs).eq(128).all()
        and meta.late.eq(161).all()
    ):
        raise ValueError("Missing ordinary heap, static buffer or replay coverage")
    a = d[d.tick.gt(0)].groupby("method")
    full["vae95"] = a.video_decode.quantile(0.95)
    full["peak_vae"] = a.video_decode.max()
    full["prep"] = (
        times[["collect_ms", "freeze_ms"]].sum(axis=1).groupby(prep.method).median()
    )
    old, new = (full.loc[m] for m in ARMS)
    passes = (
        new.late == 0
        and new.front95 <= old.front95 - 3
        and new.p50 <= old.p50
        and new.p95 <= old.p95
    )
    return full, float(meta.build_ms.iloc[0]), bool(passes)
