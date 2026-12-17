"""Pair independent, matched histories and single-intervention tests."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.axis_design import CONFIRM
from phase3.records.common import cohort, finished

from .propagation_design import FORKS, GAINS, LENGTH, TRIALS


def export(root):
    path = root / "propagate"
    info = finished(root, "propagate", thermal=True)
    config = json.loads((path / "protocol.json").read_text())
    if not (
        config["basis"] == finished(root, "axis")["signature"]
        and config["pcm"]
        == json.loads((root / "tied" / "protocol.json").read_text())["pcm"]
        and config["jobs"] == list(TRIALS)
        and config["phase"] == list(FORKS)
        and config["horizon"] == LENGTH
        and {k: tuple(v) for k, v in config["methods"].items()} == GAINS
        and info["graphs"]["eager"] == 0
    ):
        raise ValueError("History program changed")
    checks = pd.DataFrame(rows(path, "proofs.jsonl", "forks"))
    cohort(checks, job=TRIALS, tick=FORKS)
    replay = pd.DataFrame(rows(path, "inputs.jsonl", "inputs"))
    cohort(replay, job=TRIALS, i=range(config["raw_blocks"]))
    if replay.noise.nunique() != len(replay):
        raise ValueError("Duplicated random states on different seeds or blocks")
    for name, part in checks.groupby("job"):
        original = pd.DataFrame(rows(root / name, "blocks.jsonl", "n"))
        ref = original[original.method.eq("balance")].set_index("i").latent
        match = replay[replay.job.eq(name)]
        if not (
            match.source.eq(match.i.map(ref)).all()
            and part.key.eq(CONFIRM[name][0]).all()
            and part.prior.eq((part.tick - 1).map(ref)).all()
        ):
            raise ValueError("Missing original control")
    return pd.DataFrame(rows(path, "responses.jsonl", "rows"))


def evaluate(d):
    if not (
        d["mode"].isin(["screen", "latent"]).all()
        and d.key.eq(d.job.map({k: v[0] for k, v in CONFIRM.items()})).all()
        and np.isfinite(d[["gain", "early", "late", "perpendicular", "even"]])
        .all()
        .all()
        and d[["perpendicular", "even"]].ge(0).all().all()
    ):
        raise ValueError("Invalid branch or error term")
    for m in ("screen", "latent"):
        cohort(
            d[d["mode"] == m],
            job=TRIALS,
            tick=FORKS,
            method=GAINS,
            h=range(int(m == "screen"), 1 + LENGTH),
        )
    raw = d[d["mode"].eq("latent")]
    pivot = raw.pivot(index=["job", "tick", "method"], columns="h", values="gain")
    # Count positive responses only. A tiny/negative immediate gain is not
    # interpretable as a retention ratio and cannot qualify.
    good = pivot[0] > 0.01
    final = pivot[3] / pivot[0].where(good)
    q = pd.DataFrame(
        {"valid": good, "persists": final.gt(0.5), "amplifies": final.gt(1)}
    )
    n = q.groupby(level="method").sum()
    n["passes"] = n.persists >= 9
    n["initial"] = pivot[0].groupby(level="method").median()
    n["first"] = pivot[1].groupby(level="method").median()
    n["third"] = pivot[3].groupby(level="method").median()
    n["ratio"] = final.groupby(level="method").median()
    n["off_axis"] = raw[raw.h.eq(3)].groupby("method").perpendicular.median()
    n["display"] = (
        d[(d.h == 3) & d["mode"].eq("screen")].groupby("method").gain.median()
    )
    base = pivot.xs("split", level="method")[[1, 3]]
    n["compact"] = 0
    for arm in ("first", "last"):
        target = pivot.xs(arm, level="method")[[1, 3]]
        ok = base.gt(0.01) & target.ge(base * 0.8)
        n.loc[arm, "compact"] = int(ok.all(axis=1).sum())
    return n
