"""Audit small VAE color interventions without disclosing latent directions."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows

from .axis_design import CONFIRM, GAINS, PAIRED, visible_tail

SOURCES = ("call03", "call04", "call06", "call09")
CHECKS = ("call02", "call07", "call08", "call10")
PROBES = ("luma", "green", "blue", "side", "split")


def validate(probes, fits, cohort):
    cohort(fits, key=SOURCES)
    cohort(probes, key=CHECKS, method=PROBES, polarity=(1, -1))
    if not (
        fits.ms.gt(0).all()
        and fits.norm.gt(0).all()
        and probes.amplitude.between(0, 0.185).all()
        and probes.target_rms.gt(0).all()
        and np.isfinite(probes.select_dtypes("number")).all().all()
        and probes[["error", "detail", "motion", "miss95", "exposure"]]
        .ge(0)
        .all()
        .all()
    ):
        raise ValueError("Inconsistent color calibration")
    # This is only a one-step eligibility check. The criterion for using
    # feedback still depends on generated sequences with and without it.
    per = probes.groupby("key").agg(
        error=("error", "median"), floor=("gain", "min"), distortion=("motion", "max")
    )
    return bool((per.error.lt(0.65) & per.floor.gt(0) & per.distortion.le(5.0)).all())


def calibrate(root, cohort):
    folder = root / "axis"
    p = json.loads((folder / "protocol.json").read_text())
    info = json.loads((folder / "complete.json").read_text())
    if not (
        info["thermal_us"] == {"HW": 0, "SW": 0}
        and p["source"] == list(SOURCES)
        and p["hold"] == list(CHECKS)
        and info["dimensions"] == [128, 3]
        and info["release"] is False
        and p["step"] == 0.25
        and p["ridge"] == 0.015
        and p["seed"] == 637211
        and len(info["spectrum"]) == 3
        and min(info["spectrum"]) > 0
    ):
        raise ValueError("Incorrect probe setup")
    fits = pd.DataFrame(rows(folder, "sources.jsonl", "sources")).drop(columns="sha")
    probes = pd.DataFrame(rows(folder, "probes.jsonl", "rows"))
    fits["eligible"] = validate(probes, fits, cohort)
    for i, scale in enumerate(info["spectrum"]):
        fits[f"sigma{i + 1}"] = scale
    return {"color_response": probes, "color_basis": fits}


def validate_feedback(data, cohort, *, combined=False):
    if combined:
        cohort(data, job=CONFIRM, method=PAIRED)
        if not all(k == CONFIRM[j][0] for j, k in zip(data.job, data.key, strict=True)):
            raise ValueError("Unexpected portrait in the extra trials")
        must_change = data.job.eq("tied")
    else:
        cohort(data, key=["call02", "call07"], method=list(GAINS))
        must_change = data.key.eq("call02")
    if not (
        data.n.eq(1920).all()
        and data.windows.eq(480).all()
        and data.missing.between(0, 1920).all()
        and data.late.between(0, 480).all()
        and data.p95.gt(0).all()
        and data.active.between(0, 240).all()
        and data.silent_open.between(0, 1).all()
        and data.rollback.eq(True).all()
        and data[["chroma", "tail", "step95", "peak", "amplitude", "head", "shoulder"]]
        .ge(0)
        .all()
        .all()
        and np.isfinite(data.select_dtypes("number")).all().all()
        and data.changed.between(0, 239).all()
        and data.loc[
            data.method == "balance", ["changed", "active", "amplitude", "peak"]
        ]
        .eq(0)
        .all()
        .all()
        and data.loc[must_change].query("method != 'balance'").changed.gt(0).all()
    ):
        raise ValueError("Incomplete feedback or invalid conditioning trace")


def feedback(root, cohort, *, combined=False):
    from . import panels
    from .records.common import finished
    from .records.picture import feature_scores

    basis = finished(root, "axis")["signature"]
    tables = []
    trials = (
        [(name, "longface", key) for name, (key, _) in CONFIRM.items()]
        if combined
        else [("reprior", "longface", "call02"), ("reprior2", "marathon", "call07")]
    )
    methods = PAIRED if combined else GAINS
    for name, ref, key in trials:
        path = root / name
        done = finished(root, name, thermal=True)
        spec = json.loads((path / "protocol.json").read_text())
        orig = json.loads((root / ref / "protocol.json").read_text())
        (guard,) = rows(path, "guards.jsonl")
        score = finished(root, name + "-color")
        if not (
            done["n"] == 240 * len(methods)
            and spec.get("combine") == (name if combined else None)
            and done.get("tail", 0) == (visible_tail() if combined else 0)
            and not done["release"]
            and spec["basis"] == basis
            and guard["rollback"]
            and guard["portrait"] == key
            and spec["blocks"] == 240
            and spec["portraits"] == [key]
            and spec["gains"] == methods
            and spec["arms"] == list(methods)
            and spec["seed"] == (CONFIRM[name][1] if combined else orig["seed"])
            and spec["pcm"] == orig["pcm"]
            and score["stride"] == 16
            and score["rows"] == 480 * len(methods)
        ):
            raise ValueError("Unexpected history feedback protocol")
        color = pd.DataFrame(rows(root / (name + "-color"), "color.jsonl", "rows"))
        cohort(color, key=[key], method=list(methods), i=range(480))
        if not color.step.isna().eq(color.i.eq(0)).all():
            raise ValueError("Face track missing from feedback result")
        block = pd.DataFrame(rows(path, "blocks.jsonl", "n"))
        cohort(block, portrait=[key], method=list(methods), i=range(240))
        control = block[block.method == "balance"].set_index("i")
        if not combined:
            ref_block = pd.DataFrame(rows(root / ref, "blocks.jsonl", "n"))
            ref_block = ref_block[ref_block.method == "balance"].set_index("i")
            for column in ("noise", "sha", "latent", "silence"):
                if (
                    not control[column]
                    .sort_index()
                    .equals(ref_block[column].sort_index())
                ):
                    raise ValueError("Control differs from prior trajectory")
        else:
            verify_combination(root, name, block)
        block["changed"] = block.latent.ne(block.i.map(control.latent))
        block["active"] = block.peak.gt(0)
        if block.loc[block.i.eq(0), "changed"].any():
            raise ValueError("Intervention precedes its input")
        cost = block.groupby("method").agg(
            changed=("changed", "sum"),
            active=("active", "sum"),
            amplitude=("amplitude", "mean"),
            peak=("peak", "max"),
        )
        end = (
            color[color.i.ge(386)]
            .groupby("method")
            .agg(
                chroma=("chroma", "median"),
                tail=("tail", "median"),
                asymmetry=("asymmetry", "median"),
                y=("y", "median"),
            )
        )
        end["step95"] = color.groupby("method").step.quantile(0.95)
        appearance = feature_scores(root, name).drop(columns="n")
        metrics = panels.long_run(root, name).merge(
            appearance, on=["key", "method", "job"], validate="1:1"
        )
        metrics = metrics.join(cost, on="method").join(end, on="method")
        tables.append(metrics.assign(rollback=guard["rollback"]))
    result = pd.concat(tables, ignore_index=True)
    validate_feedback(result, cohort, combined=combined)
    return result


def verify_combination(root, name, block):
    # Field evidence from frame i is allowed to influence only later frames.
    group = block.pivot(index="i", columns="method", values=["sha", "latent", "peak"])
    active = np.flatnonzero(group.peak.local.astype(float).gt(0))
    n = int(active[0] + 1) if len(active) else len(group)
    if not (
        group.sha.balance.iloc[:n].equals(group.sha.local.iloc[:n])
        and group.latent.balance.iloc[:n].equals(group.latent.local.iloc[:n])
    ):
        raise ValueError("Changed output before the first correction")
    if name == "tied":
        before = pd.DataFrame(rows(root / "reprior", "blocks.jsonl", "n"))
        fields = ["latent", "noise", "silence"]
        prior = (
            before[before.method.isin(PAIRED)]
            .set_index(["method", "i"])[fields]
            .sort_index()
        )
        now = block.set_index(["method", "i"])[fields].sort_index()
        if not prior.equals(now):
            raise ValueError("The shared tint estimate altered the original trajectory")
