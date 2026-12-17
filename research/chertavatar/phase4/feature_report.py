"""Audit the latent diagnostic without storing user or media content."""

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort, finished

from .features import REGIONS, RIDGE, SAMPLES, SKIP, SPLIT, TARGETS, TRIALS

# Chosen physically, before inspecting the state/label correspondence.
ZONE = {"iris": "eyes", "turn": "nose", "gap": "lips", "lid": "eyes"}


def export(root):
    doc = finished(root, "features")
    if not (
        doc["ridge"] == RIDGE
        and doc["samples"] == SAMPLES
        and doc["split"] == SPLIT
        and doc["gap"] == SKIP
        and not doc["release"]
    ):
        raise ValueError("Changed fitting schedule")
    return {"readout": pd.DataFrame(rows(root / "features", "readout.jsonl", "rows"))}


def assess(d):
    cohort(
        d,
        job=TRIALS,
        mode=["transfer", "same", "wrongTime"],
        case=REGIONS,
        name=TARGETS.keys(),
    )
    counts = d.groupby(["job", "name", d["mode"].eq("same")])[["level", "n"]].nunique()
    n = np.where(d["mode"].eq("same"), SAMPLES - 1 - SPLIT - SKIP, SAMPLES - 1)
    if not (
        counts.eq(1).all().all()
        and d.n.between(60, n).all()
        and np.isfinite(d.select_dtypes("number")).all().all()
        and d.error.ge(0).all()
        and d.level.gt(0).all()
        and d.alignment.abs().le(1.00001).all()
        and np.allclose(1 - (d.error / d.level) ** 2, d.fraction, atol=0.0001)
    ):
        raise ValueError("Mismatched model and null interventions")
    value = d.set_index(["job", "name", "case", "mode"]).fraction.unstack("mode")
    part = value.reset_index()
    arm = part[part.name.map(ZONE).eq(part["case"])].set_index(["job", "name"])
    for control in ("wall", "all"):
        arm[control] = value.xs(control, level="case").transfer
    arm["passes"] = (
        arm.transfer.gt(0) & arm.transfer.gt(arm.wrongTime) & arm.transfer.gt(arm.wall)
    )
    out = arm.drop(columns="case").groupby("name").median()
    out["passes"] = arm.groupby("name").passes.sum()
    out["candidate"] = (
        out.passes.eq(4) & out.transfer.ge(0.10) & out.transfer.gt(out["all"])
    )
    return out


def calibrated(root):
    from .personal import PREFIX

    meta = finished(root, "personal")
    if (
        meta["ridge"],
        meta["split"],
        meta["gap"],
        tuple(meta["prefix"]),
        meta["release"],
    ) != (RIDGE, SPLIT, SKIP, PREFIX, False):
        raise ValueError("Unexpected data prefix or regression")
    return pd.DataFrame(rows(root / "personal", "probe.jsonl", "rows"))


def personal(d):
    from .personal import MODES, PREFIX, REGIONS

    cohort(d, job=TRIALS, case=REGIONS, mode=MODES, prefix=PREFIX)
    foreign = d[d["mode"] == "foreign"]
    if not (
        d.n.eq(SAMPLES - SPLIT - SKIP - 1).all()
        and d.groupby("job")[["level", "drift"]].nunique().eq(1).all().all()
        and foreign.groupby(["case", "job"]).fraction.nunique().eq(1).all()
        and (d.drift >= 0).all()
        and (d.error >= 0).all()
        and (d.level > 0).all()
        and np.isfinite(d.select_dtypes("number")).all().all()
        and d.alignment.abs().le(1.00001).all()
        and np.allclose(1 - (d.error / d.level) ** 2, d.fraction, atol=0.0001)
    ):
        raise ValueError("Different test time or erroneous calibration result")
    q = d.pivot(index=["prefix", "case", "job"], columns="mode", values="fraction")
    x = q.xs("fixed", level="case").copy()
    x["lag"] = q.xs("lag", level="case").early
    x["wall"] = q.xs("wall", level="case").early
    x["wide"] = q.xs("wide", level="case").early
    ok = x.early.gt(0) & x.early.gt(x.wrongTime) & x.early.gt(x.wall)
    t = x.groupby(level="prefix").median()
    t["passes"] = ok.groupby(level="prefix").sum()
    t["candidate"] = t.passes.eq(4) & t.early.ge(0.2) & (t.index == 128)
    return t


def other(root):
    import json
    from pathlib import Path

    from .other_speech import BLOCKS

    meta = finished(root, "unseen", thermal=True)
    m = finished(root, "unseen-sc")
    if meta["graphs"]["eager"] or meta["release"] or m["release"]:
        raise ValueError("Incomplete graph or incorrect release")
    r = pd.DataFrame(rows(root / "unseen", "records.jsonl", "rows"))
    cohort(r, job=TRIALS, clip=range(4), i=range(BLOCKS))
    p = Path(__file__).resolve().parents[1] / "replay" / "cases.json"
    audio = {i: d["pcm_sha"] for i, d in enumerate(json.loads(p.read_text())[::2])}
    if not (
        r.source.eq(r["clip"].map(audio)).all()
        and r.source.nunique() == 4
        and r.groupby(["job", "i"]).noise.nunique().eq(1).all()
        and r.groupby("job").key.nunique().eq(1).all()
        and r.key.nunique() == 4
    ):
        raise ValueError("Different source or random draws")
    return pd.DataFrame(rows(root / "unseen-sc", "probes.jsonl", "rows"))


def transfer(d, early):
    from .other_speech import BLOCKS
    from .personal import MODES, PREFIX

    cohort(
        d,
        job=TRIALS,
        mode=(*MODES, "shift7"),
        panel=["later", "different"],
        prefix=PREFIX,
    )
    a = d[(d.panel == "later") & (d["mode"] != "shift7")]
    fields = ["job", "mode", "prefix"]
    b = early[early["case"] == "fixed"]
    x = d[d.panel == "different"]
    if not (
        np.allclose(
            a.set_index(fields).fraction.sort_index(),
            b.set_index(fields).fraction.sort_index(),
            atol=0.0001,
        )
        and x.groupby("job")[["level", "n"]].nunique().eq(1).all().all()
        and x.n.between(60, 4 * (4 * BLOCKS - 1)).all()
        and np.isfinite(d.select_dtypes("number")).all().all()
        and (d.error.ge(0) & d.level.gt(0) & d.alignment.abs().le(1.00001)).all()
        and np.allclose(1 - (d.error / d.level) ** 2, d.fraction, atol=0.0001)
    ):
        raise ValueError("Changed probe or comparison")
    return d.groupby(["panel", "prefix", "mode"]).fraction.median().unstack("mode")


def double(root, job="intratick"):
    from .intratick import PREFIX as n

    meta = finished(root, job)
    if meta["release"] or meta["prefix"] != n or meta["ridge"] != RIDGE:
        raise ValueError("Changed calibration")
    return pd.DataFrame(rows(root / job, "timesteps.jsonl", "rows"))


def measures(d, methods, clips, *, scale=False):
    from .intratick import HEADS, MASKS
    from .other_speech import BLOCKS

    design = {"panel": ["later", "different"], "variant": MASKS} if scale else {}
    cohort(d, job=TRIALS, clip=clips, method=methods, name=HEADS, **design)
    target = ["energy", "mse_sum"]
    pivot = d.set_index([*design, "job", "clip", "method", "name"])[target]
    later = d.panel.eq("later") if scale else d["clip"].eq(0)
    fixed = ["panel"] if scale else []
    if not (
        np.isfinite(d.select_dtypes("number")).all().all()
        and d.energy.gt(0).all()
        and d.mse_sum.ge(0).all()
        and d.n.eq(np.where(later, SAMPLES - SPLIT - SKIP - 1, 4 * BLOCKS - 2)).all()
        and d.groupby([*fixed, "job", "clip", "name"]).energy.nunique().eq(1).all()
        and np.allclose(d.fraction, 1 - d.mse_sum / d.energy, rtol=0.00001, atol=1e-6)
        and np.allclose(
            pivot.xs("both", level="name").sort_index(),
            (
                pivot.xs("cross", level="name") + pivot.xs("within", level="name")
            ).sort_index(),
            atol=1e-9,
        )
    ):
        raise ValueError("Unaligned or incomplete sample comparison")
    if scale:
        if d[later].groupby(["job", "name"]).energy.nunique().ne(1).any():
            raise ValueError("Long reference changed between folds")
        return
    saved = d.assign(panel=np.where(later, "later", "different"))
    g = saved.groupby(["panel", "job", "method", "name"])[target].sum()
    results = (1 - g.mse_sum / g.energy).unstack(["method", "name"])
    return results, d[d.name.eq("both")].groupby(
        ["clip", "method"]
    ).fraction.median().unstack()


def slices(d):
    from .intratick import METHODS

    results, clips = measures(d, METHODS, range(5))
    h = results["history"]
    top = results.xs("both", level="name", axis=1)
    status = top.groupby(level="panel").median()
    for against in ("current", "pooled"):
        status[against + "_gain"] = (
            (h.both - top[against]).groupby(level="panel").median()
        )
    status["min_head"] = h[["cross", "within"]].min(axis=1).groupby(level="panel").min()
    status["wins"] = (
        h.both.gt(top[["stale", "shift7"]].max(axis=1)).groupby(level="panel").sum()
    )
    status["passes"] = (
        status.history.ge(0.20)
        & status.current_gain.ge(0.05)
        & status.pooled_gain.ge(0.05)
        & status.min_head.gt(0)
        & status.wins.eq(len(TRIALS))
    )
    return status, clips


def variation(d, reference):
    from .intratick import ROTATE

    result, clips = measures(d, ROTATE, range(1, 5))
    fields = ["job", "clip", "name"]

    def original(t):
        return (
            t[t.method.eq("history") & t["clip"].ne(0)]
            .set_index(fields)[["energy", "mse_sum", "n"]]
            .sort_index()
        )

    a, b = map(original, (d, reference))
    if not a.index.equals(b.index) or not np.allclose(a, b, rtol=0.00001, atol=1e-9):
        raise ValueError("Changed test or prefix calibration")
    scores = result.xs("both", level="name", axis=1)
    slots = result["mixed"][["cross", "within"]]
    success = (
        scores.mixed.median() >= 0.20
        and scores.mixed.gt(
            scores[["history", "long", "time", "rotated"]].max(axis=1)
        ).all()
        and slots.gt(0).all().all()
        and clips.mixed.gt(0).sum() >= 3
    )
    return scores.assign(minimum_slot=slots.min(axis=1), passes=success), clips


def location(d, reference):
    from .intratick import AMOUNTS

    measures(d, AMOUNTS, range(1, 5), scale=True)
    base = d[d.panel.eq("different") & d.variant.eq("fixed")]

    def compare(src):
        return (
            src[src.method.eq("mixed")]
            .set_index(["job", "clip", "name"])[["energy", "mse_sum"]]
            .sort_index()
        )

    a, b = compare(base), compare(reference)
    if not a.index.equals(b.index) or not np.allclose(a, b, rtol=0.0001, atol=1e-8):
        raise ValueError("Changed matched control")
    # Target energy for the 463 steps is the same across all four folds,
    # so the long pass is the mean score of four fits to the same timeline.
    levels = ["panel", "job", "method", "variant", "name"]
    t = d.groupby(levels)[["energy", "mse_sum"]].sum()
    totals = (1 - t.mse_sum / t.energy).unstack(["variant", "name"])
    arms = totals.xs("both", axis=1, level="name")
    keys = ["panel", "method"]
    summary = arms.groupby(level=keys).median()
    for name in ("fixed", "scaled", "upper"):
        summary[name + "_min"] = (
            totals[name][["cross", "within"]].min(axis=1).groupby(level=keys).min()
        )
    gap = arms.scaled - arms.fixed
    small = gap.index.get_level_values("job") == "tied3"
    summary["small_gain"] = gap[small].droplevel("job")
    summary["other_gain"] = gap[~small].groupby(level=keys).median()
    summary["scale_gate"] = summary.small_gain.gt(0) & summary.other_gain.gt(0)
    full = summary.xs("full", level="method")
    mixed = summary.xs("mixed", level="method")
    gain = full[["fixed", "scaled", "upper"]] - mixed[["fixed", "scaled", "upper"]]
    low = full[["fixed_min", "scaled_min", "upper_min"]].copy()
    low.columns = gain.columns
    return summary, arms, gain, (gain.gt(0) & low.gt(0)).all()
