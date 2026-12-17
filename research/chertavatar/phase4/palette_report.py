"""Audit known perturbations independently from already corrected video."""

import itertools

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.axis_design import CONFIRM
from phase3.records.common import cohort

from .palette import CASTS, GAINS, MOTIONS, PORTRAITS, SHIFTS


def export(root):
    p = root / "palette"
    return {
        "palette": pd.DataFrame(rows(p, "challenge.jsonl", "pairs")).rename(
            columns={"motion": "mode", "cast": "challenge"}
        ),
        "palette_residual": pd.DataFrame(rows(p, "saved.jsonl", "checks")),
    }


def audit(test, actual):
    motion = [("still", 0), *itertools.product(MOTIONS[1:], SHIFTS)]
    shifts = [("none", 0), *itertools.product(CASTS[1:], GAINS)]
    if sorted(
        test[["key", "mode", "offset", "challenge", "level"]].itertuples(
            index=False, name=None
        )
    ) != sorted(
        (p, *m, *s) for p, m, s in itertools.product(PORTRAITS, motion, shifts)
    ):
        raise ValueError("Missing color, motion or portrait")
    cohort(actual, job=CONFIRM, block=range(240))
    for t in (test, actual):
        if not (
            np.isfinite(t.select_dtypes("number")).all().all()
            and t[["energy", "direct", "lower"]].ge(0).all().all()
            and t.lower.le(t.direct + 2e-5).all()
            and t.ratio.between(0, 1).all()
            and t.soft.between(0, 1).all()
        ):
            raise ValueError("Invalid palette displacement")
    rr = (test.lower / test.direct.clip(lower=1e-4)).clip(0, 1)
    w = (3 * rr - 1).clip(0, 1)
    if not (
        np.allclose(rr, test.ratio, atol=1e-5)
        and np.allclose(w * w * (3 - 2 * w), test.soft, atol=1e-5)
        and test.loc[(test["mode"] == "roll") & (test.challenge == "none"), "lower"]
        .le(1e-5)
        .all()
        and test.loc[test.challenge == "none", "target"].eq(0).all()
        and test.target.ge(0).all()
        and (test["dot"] ** 2 <= test.target * test.energy * 1.00001 + 1e-6).all()
        and actual.key.eq(actual.job.map({k: v[0] for k, v in CONFIRM.items()})).all()
        and actual.retained.between(0, actual.energy + 1e-6).all()
    ):
        raise ValueError("Broken color or inconsistent reference")
    moved = test[test["mode"] != "still"]
    result = []
    for cast, part in moved.groupby("challenge"):
        for name, gain in [
            ("base", np.ones(len(part))),
            ("soft", part.soft),
            ("majority", part.ratio.ge(0.5).astype(float)),
        ]:
            weight = part.energy * gain**2
            correct = part["dot"] * gain
            e = (part.target - 2 * correct + weight).mean()
            result.append(
                {
                    "cast": cast,
                    "method": name,
                    "n": len(part),
                    "active": int((weight > 1e-6).sum()),
                    "mse": e,
                    "error": weight.sum() / max(1e-8, part.energy.sum()),
                    "alignment": correct.sum() / max(1e-8, part["dot"].sum())
                    if cast not in ("luma", "none")
                    else 0.0,
                }
            )
    final = (
        actual[actual.block.ge(193)]
        .groupby("job")
        .agg(
            energy=("energy", "mean"),
            kept=("retained", "mean"),
            lower=("lower", "median"),
            direct=("direct", "median"),
            support=("soft", "mean"),
        )
    )
    return pd.DataFrame(result), final
