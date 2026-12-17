"""Require direction, held utterance and the equal-energy channel control."""

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort, finished

from .direction import ARMS, SEED, SLOT_LABELS, SLOTS, TRIALS
from .direction_score import verify
from .intratick import HEADS
from .other_speech import BLOCKS


def read(root, job, methods):
    layout = finished(root, job, thermal=True)
    verify(layout, methods)
    arm = pd.DataFrame(rows(root / job, "windows.jsonl", "rows"))
    cohort(arm, job=TRIALS, clip=range(4), i=range(BLOCKS))
    if not (
        arm["repeat"].all()
        and arm.seed.eq(
            arm.job.map(dict(zip(TRIALS, range(4), strict=True))) * 100
            + arm["clip"]
            + SEED
        ).all()
        and arm.latent.nunique() == len(arm)
        and arm.rgb.nunique() == len(arm)
    ):
        raise ValueError("Missing matched controls or repeated interventions")
    control = arm.set_index(["job", "clip", "i"])[
        ["latent", "head", "seed"]
    ].sort_index()
    measurements = root / (job + "-sc")
    return (
        control,
        pd.DataFrame(rows(measurements, "effect.jsonl", "effect")),
        pd.DataFrame(rows(measurements, "readout.jsonl", "readout")),
        pd.DataFrame({"ms": layout["costs"]}),
    )


def export(root):
    _, effect, fit, cost = read(root, "mouthsign", ARMS)
    return {"direction_effect": effect, "direction_fit": fit, "direction_cost": cost}


def slots(root):
    source, _, a, _ = read(root, "mouthsign", ARMS)
    new, effect, b, cost = read(root, "mouthslots", SLOTS)
    pd.testing.assert_frame_equal(source, new, check_exact=True)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    return {"slot_effect": effect, "slot_cost": cost}


def transfer(fit, calibration):
    cohort(fit, job=TRIALS, clip=range(1, 5), name=HEADS)
    fields = ["energy", "mse_sum"]
    df = fit.set_index(["job", "clip", "name"])[fields]
    if not (
        fit.n.eq(4 * BLOCKS - 2).all()
        and np.isfinite(fit.select_dtypes("number")).all().all()
        and fit.energy.gt(0).all()
        and fit.mse_sum.ge(0).all()
        and np.allclose(1 - fit.mse_sum / fit.energy, fit.fraction, atol=1e-6)
        and np.allclose(
            df.xs("both", level=2).sort_index(),
            (df.xs("cross", level=2) + df.xs("within", level=2)).sort_index(),
            atol=1e-9,
        )
    ):
        raise ValueError("Mismatched motion scores")
    former = calibration[
        calibration.panel.eq("different")
        & calibration.variant.eq("fixed")
        & calibration.method.eq("full")
    ]
    cohort(former, job=TRIALS, clip=range(1, 5), name=HEADS)

    def pool(t):
        h = t.groupby(["job", "name"])[fields].sum()
        return (1 - h.mse_sum / h.energy).unstack()

    return pool(fit).assign(previous=pool(former).both)


def paired(e, cost, methods):
    cohort(e, job=TRIALS, clip=range(1, 5), i=range(BLOCKS), method=methods[1:])
    fields = ["job", "clip", "i"]
    if not (
        len(cost) == 8
        and np.isfinite(cost.ms).all()
        and cost.ms.gt(0).all()
        and np.isfinite(e.select_dtypes("number")).all().all()
        and e.groupby(fields).gap.nunique().eq(1).all()
        and np.allclose(e.straight + e.mirror, e.early + e.late, atol=1e-7)
        and e[["inside", "outside"]].ge(0).all().all()
        and e.gap.ge(0).all()
    ):
        raise ValueError("Incompatible paired effects")
    x = e.assign(average=(e.early + e.late) * 0.5).set_index([*fields, "method"])

    def signed(a, b):
        first, second = (x.xs(k, level="method").sort_index() for k in (a, b))
        out = (first - second) * 0.5
        out["gap"] = first.gap
        for metric in ("inside", "outside"):
            out[metric] = (first[metric] + second[metric]) * 0.5
        out["positive"] = out.average.gt(0)
        return out

    return signed


def effects(e, cost):
    signed = paired(e, cost, ARMS)
    main = signed("plus", "minus")
    sham = signed("shamUp", "shamDown")
    baseline = float(sham.average.abs().median())
    by_job = main.groupby(level="job").average.median()
    by_case = main.groupby(level="clip").average.median()
    passed = bool(
        main.average.median() >= 0.01
        and main.positive.mean() >= 0.75
        and by_job.gt(0).all()
        and by_case.gt(0).all()
        and main.average.median() >= 2 * baseline
    )
    report = pd.DataFrame(
        [
            {
                "method": method,
                "median": g.average.median(),
                "mad_zero": g.average.abs().median(),
                "wins": g.positive.sum(),
                "before": g.before.abs().median(),
                "early": g.early.median(),
                "late": g.late.median(),
                "outside": g.outside.median(),
                "inside": g.inside.median(),
                "mirror_agreement": (np.sign(g.straight) == np.sign(g.mirror)).mean(),
            }
            for method, g in (("readout", main), ("sham", sham))
        ]
    )
    return report, by_job, by_case, passed


def time_slots(effect, cost, original, prior_cost):
    """Test for a localized intervention separately in each temporal direction."""
    axes = paired(effect, cost, SLOTS)
    prior = paired(original, prior_cost, ARMS)
    sham = prior("shamUp", "shamDown")
    report = []
    raw = {}
    for label in SLOT_LABELS:
        target = "early" if label.startswith("early") else "late"
        other = "late" if target == "early" else "early"
        paired_effect = axes(label + "Up", label + "Down")
        if not paired_effect.gap.equals(sham.gap):
            raise ValueError("Different unmodified mouth opening")
        hit = paired_effect[target]
        side = paired_effect[other].abs().median()
        placebo = sham[target].abs().median()
        medians = [hit.groupby(level=group).median() for group in ("job", "clip")]
        strength = bool(
            hit.median() >= 0.01
            and hit.gt(0).mean() >= 0.75
            and all(m.gt(0).all() for m in medians)
            and hit.median() >= 2 * placebo
        )
        if label == target:
            raw[target] = side
        report.append(
            {
                "method": label,
                "target": hit.median(),
                "positive": int(hit.gt(0).sum()),
                "sham": placebo,
                "other": side,
                "before": paired_effect.before.abs().median(),
                "outside": paired_effect.outside.median(),
                "worst_face": medians[0].min(),
                "worst_audio": medians[1].min(),
                "strength": strength,
                "selective": bool(
                    label != target
                    and strength
                    and raw[target] > 0
                    and side <= hit.median() * 0.5
                    and side <= raw[target] * 0.75
                ),
            }
        )
    return pd.DataFrame(report)
