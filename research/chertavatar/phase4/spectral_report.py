"""Preserve matched observations for the silent-reference ablation."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.panels import long_run
from phase3.records.common import SUBJECTS, cohort, finished
from phase3.records.picture import feature_samples
from phase3.score_iqa import SHA

PAIR = ["key", "method"]
ARMS = ("joint", "fixedLow", "liveLow", "fixedAll")
BANDS = ["low", "middle", "high", "low_err", "middle_err", "high_err"]
HIST = {
    "longface": ("call02", 240),
    "marathon": ("call07", 240),
    "steady": ("call02", 469),
    "steady2": ("call07", 469),
}


def check_bands(hist, test=None):
    for job, (who, total) in HIST.items():
        starts = (0, (total - 15) // 2 // 5 * 5, total - 15)
        cohort(
            hist[hist.job.eq(job)],
            key=[who],
            method=["balance", "joint"] if total == 469 else ["balance"],
            block=[i for a in starts for i in range(a, a + 15)],
            j=[1, 5],
        )
    if set(hist.job) != set(HIST):
        raise ValueError("Unexpected diagnostic")
    if test is not None:
        cohort(
            test, job=["spectrum"], key=SUBJECTS, method=ARMS, block=range(24), j=[1, 5]
        )
        if (
            not test[test.block < 4]
            .groupby(["key", "block", "j"])[BANDS]
            .nunique()
            .eq(1)
            .all()
            .all()
        ):
            raise ValueError("Different frequency baseline")
    for t in (hist, test):
        if t is None:
            continue
        count = t.job.map({**{k: n for k, (_, n) in HIST.items()}, "spectrum": 24})
        if not (
            t.section.eq(3 * t.block // count).all()
            and np.isfinite(t[BANDS + ["mean"]]).all().all()
            and t[BANDS].ge(0).all().all()
        ):
            raise ValueError("Invalid spectral measurements")


def control(root):
    spec = json.loads((root / "spectrum/protocol.json").read_text())
    prev = json.loads((root / "linked/protocol.json").read_text())
    a = finished(root, "spectrum", thermal=True)
    if not (
        spec["gain"] == 0.06
        and spec["layers"] == [4, 8, 12, 16, 20, 23]
        and spec["cue_policy"] == "automatic"
        and spec["common"] == 4
        and spec["blocks"] == 24
        and spec["reuse_history"] == "single"
        and all(spec[k] == prev[k] for k in ("pcm", "portraits", "seed", "blocks"))
        and all(x["eager"] == 0 for x in (a["control"], a["trial"]))
    ):
        raise ValueError("Unexpected portrait trial")
    data = pd.DataFrame(rows(root / "spectrum", "blocks.jsonl", "n"))
    ref = pd.DataFrame(rows(root / "linked", "blocks.jsonl", "n"))
    group = ["portrait", "i"]
    grouped = data.groupby(group)
    identical = grouped.latent.nunique()
    checks = data[data.method.eq("joint")].set_index(group).sort_index()
    recorded = ref[ref.method.eq("balance")].set_index(group).sort_index()
    if not (
        identical.index.equals(recorded.index)
        and identical.eq(1).eq(identical.index.get_level_values("i") < 4).all()
        and identical[identical != 1].eq(4).all()
        and grouped.noise.nunique().eq(1).all()
        and checks[["latent", "noise"]].equals(recorded[["latent", "noise"]])
        and data.shared.eq(data.i < 4).all()
        and grouped.sha.nunique().eq(1).equals(identical.eq(1))
    ):
        raise ValueError("Unpaired control or missing intervention")
    costs = data[~data.shared].copy()
    costs["ms"] = costs.front + costs.back
    costs["late"] = (costs[["front", "back"]] > 640).sum(axis=1)
    past = {
        d["portrait"]: d["initial"]
        for d in map(
            json.loads, (root / "linked/guards.jsonl").read_text().splitlines()
        )
    }
    setup = []
    seen = set()
    for line in (root / "spectrum/guards.jsonl").read_text().splitlines():
        d = json.loads(line)
        who = d["portrait"]
        if not (
            d["proof"] == checks.loc[(who, 0), "sha"]
            and d["initial"] == past[who]
            and len(d["anchors"]) == 12
            and not seen.intersection(d["anchors"])
        ):
            raise ValueError("Anchor bank not isolated")
        seen.update(d["anchors"])
        setup.append(
            {
                "key": who,
                "prefill": d["ms"],
                "copy": d["stage"],
                "bytes": d["bytes"],
                "unchanged": 24,
                "shared": 4,
                "allocated": a["allocated"],
                "reserved": a["reserved"],
            }
        )
    return costs.rename(columns={"portrait": "key"})[
        PAIR + ["i", "front", "back", "ms", "late"]
    ], pd.DataFrame(setup)


def export(root):
    # Keep model weights, image embeddings, hashes and raw activations private.
    def table(job, file, field="rows"):
        return pd.DataFrame(rows(root / job, file + ".jsonl", field))

    costs, setup = control(root)
    summary = long_run(root, "spectrum")
    tracks = table("spectrum-sc", "tracks", "frames").sort_values(PAIR + ["i", "j"])
    tracks["step"] = tracks.groupby(PAIR).light.diff().abs()
    tracks["opened"] = (tracks.silent & tracks.gap.gt(0.08)).astype(int)
    measures = tracks.groupby(PAIR).agg(
        step95=("step", lambda x: x.quantile(0.95)), opened=("opened", "sum")
    )
    scores = feature_samples(root, "spectrum")
    cohort(scores, key=SUBJECTS, method=ARMS, i=range(48))
    if finished(root, "iq-spectrum")["weights"] != SHA:
        raise ValueError("Incompatible quality model")
    visual = table("iq-spectrum", "technical")
    cohort(visual, key=SUBJECTS, method=ARMS, width=[512], n=[16], panel=["all"])
    summary = (
        summary.set_index(PAIR)[
            [
                "n",
                "missing",
                "head",
                "shoulder",
                "active_range",
                "corr",
                "detail",
                "light95",
                "face",
            ]
        ]
        .join(scores[scores.i >= 32].groupby(PAIR)[["initial", "source"]].median())
        .join(visual.set_index(PAIR)["mean"].rename("musiq"))
        .join(measures)
    )
    return {
        "frequency": table("bands", "bands"),
        "spectrum": table("bands-spectrum", "bands"),
        "anchor": summary.reset_index(),
        "anchor_speed": costs,
        "anchor_setup": setup,
    }


def evaluate(hist, test, metrics, costs, setup):
    check_bands(hist, test)
    cohort(metrics, key=SUBJECTS, method=ARMS, n=[192])
    cohort(setup, key=SUBJECTS, shared=[4], unchanged=[24])
    cohort(costs, key=SUBJECTS, method=ARMS, i=range(4, 24))
    if not (
        np.allclose(costs.ms, costs.front + costs.back)
        and ((costs[["front", "back"]] > 640).sum(axis=1) == costs.late).all()
        and costs[["front", "back"]].gt(0).all().all()
        and setup[["prefill", "copy", "bytes"]].gt(0).all().all()
        and all(
            np.isfinite(t.select_dtypes("number")).all().all()
            for t in (metrics, costs, setup)
        )
    ):
        raise ValueError("Invalid timing or incomplete diagnostics")
    per = (
        test[test.section == 2]
        .groupby(PAIR)[BANDS]
        .median()
        .join(metrics.set_index(PAIR))
    )
    med = per.groupby("method").median()
    med["opened"] = metrics.groupby("method").opened.sum()
    med["missing"] = metrics.groupby("method").missing.sum()
    med = med.join(
        costs.groupby("method").agg(
            median=("ms", "median"),
            p95=("ms", lambda x: x.quantile(0.95)),
            late=("late", "sum"),
        )
    )
    base = med.loc["joint"]
    errors = per.low_err.unstack()
    choices = {}
    for method, v in med.iterrows():
        choices[method] = {
            "wins": int(
                (errors.drop(columns=method).gt(errors[method], axis=0).sum()).min()
            ),
            "similarity": v.initial > base.initial and v.source >= base.source,
            "quality": v.musiq >= base.musiq and v.step95 <= 1.05 * base.step95,
            "movement": all(
                v[k] >= 0.9 * base[k] for k in ("head", "shoulder", "active_range")
            ),
            "silent": v.opened <= base.opened and v.missing <= base.missing,
            "realtime": v.late == 0 and v.p95 <= 1.05 * base.p95,
        }
    return med.join(pd.DataFrame.from_dict(choices, orient="index"))
