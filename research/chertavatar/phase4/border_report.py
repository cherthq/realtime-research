"""Compare the decoder against exact contiguous latent paths for every treatment."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import SUBJECTS, cohort, finished

METHODS = ("base", "pixels", "fused", "last")
SAMPLES = 3


def export(root):
    path = root / "border"
    spec = json.loads((path / "protocol.json").read_text())
    done = finished(root, "border", thermal=True)
    cfg = done["stats"]
    if (
        done["release"]
        or tuple(spec["methods"]) != METHODS
        or spec["samples"] != SAMPLES
        or set(cfg) != set(METHODS[1:])
    ):
        raise ValueError("Wrong border test")
    frame = pd.DataFrame(rows(path, "times.jsonl", "rows"))
    original = {d["key"]: d["raw"] for d in rows(root / "eofit", "paths.jsonl")}
    if not frame.mismatch.eq(0).equals(frame.sha.eq(frame.key.map(original))):
        raise ValueError("RGB digest and count disagree")
    proof = pd.DataFrame(
        [
            {
                "method": m,
                "fused": d["fused"],
                "fallback": d.get("fallback", 0),
                "unchanged": d.get("unsupported", 0),
                "verified": d["verified"],
                "blocks": d.get("blocks", 0),
            }
            for m, d in cfg.items()
        ]
    )
    return {"border": frame.drop(columns=["sha"]), "border_checks": proof}


def audit(data, proof):
    cohort(data, key=SUBJECTS, method=METHODS, i=range(SAMPLES))
    cohort(proof, method=METHODS[1:])
    cohort(data, key=SUBJECTS, rank=range(len(METHODS)), i=range(SAMPLES))
    if not (
        np.isfinite(data.select_dtypes("number")).all().all()
        and proof.fused.gt(0).all()
        and proof.verified.gt(0).all()
        and data.ms.gt(0).all()
        and data.peak.between(0, 255).all()
        and data.absolute.ge(0).all()
        and data.absolute.le(data.peak).all()
        and data.mismatch.between(0, 192 * 384 * 512 * 3).all()
        and data.peak.eq(0).equals(data.mismatch.eq(0))
        and data.absolute.eq(0).equals(data.mismatch.eq(0))
        and data[data.method.isin(["base", "pixels"])].mismatch.eq(0).all()
    ):
        raise ValueError("Changed control or invalid timing")
    result = data.groupby("method").agg(
        median=("ms", "median"),
        p95=("ms", lambda t: t.quantile(0.95)),
        max_delta=("peak", "max"),
        altered=("mismatch", lambda s: s.ne(0).sum()),
        fraction=("mismatch", lambda s: s.mean() / (192 * 384 * 512 * 3)),
    )
    for name in ("median", "p95"):
        result[name + "_gain"] = 1 - result[name] / result.loc["pixels", name]
    t = data.pivot(index=["key", "i"], columns="method", values="ms")
    result["faster"] = t.lt(t.pixels, axis=0).sum()
    result["passed"] = (
        result.max_delta.eq(0) & result.median_gain.ge(0.05) & result.p95_gain.ge(0.05)
    )
    return result
