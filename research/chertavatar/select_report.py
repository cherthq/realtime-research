"""Analyze paired generator-history interventions without reading private frames."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase1 import movement, read, reduce, summary
from pulse_report import COLUMNS, TRAJECTORIES

ARMS = ("joint", "bounded", "restore", "selective", "uniform")
LABELS = {
    "bounded": "Current cue",
    "selective": "Selective history",
    "restore": "Full reset",
    "uniform": "Uniform reduction",
}


def spatial(df):
    expected = {(key, i, a) for key in TRAJECTORIES for i in range(5) for a in LABELS}
    groups = df.groupby(["pair", "block", "arm"])
    if (
        set(groups.groups) != expected
        or not np.isfinite(df[COLUMNS]).all().all()
        or any(sorted(g.tick) != list(range(32)) for _, g in groups)
    ):
        raise ValueError("Incomplete region measurements")
    per = groups[COLUMNS].mean().reset_index()
    if per[(per.arm == "restore") & (per.block >= 2)].mae.max() != 0:
        raise ValueError("Reset should reproduce control after decoder overlap")
    return per


def seams(d):
    # First displayed tick per successor, compared with five native ticks either side.
    rows = []
    for (pair, arm), g in d.groupby(["pair", "arm"]):
        if g.t.duplicated().any():
            raise ValueError("Duplicate boundary frame")
        for k in range(1, 5):
            t = 32 * k
            first = t + int((89 + t) % 25 == 24)
            x = g[g.t == first]
            if len(x) != 1 or int(x.dt.iloc[0]) != 1 + int(
                (89 + t - 1) % 25 == 24 or first != t
            ):
                raise ValueError("Missing presentation boundary")
            before = g[g.t.between(t - 5, t - 1)]
            after = g[g.t.between(first + 1, t + 5)]
            ref = pd.concat([before, after]).change.median()
            delta = x.change.iloc[0]
            rows.append(
                {
                    "pair": pair,
                    "arm": arm,
                    "block": k,
                    "boundary": delta,
                    "neighbor": ref,
                    "excess": delta - ref,
                }
            )
    return pd.DataFrame(rows)


def chart(root, per, edge):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), layout="constrained")
    for ax, data, metric, title in zip(
        axes,
        [per, per, edge],
        ["outside", "mouth", "boundary"],
        ["Outside the mouth", "Mouth", "Change across boundary"],
        strict=True,
    ):
        for (a, name), c in zip(
            LABELS.items(), ["#8152a7", "#00736d", "#606979", "#c26321"], strict=True
        ):
            series = data[data.arm == a].groupby("block")[metric].median()
            ax.plot(
                series.index, series.values, color=c, lw=2, marker="o", ms=4, label=name
            )
        ax.set_xticks(sorted(data.block.unique()))
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("One listening cue in block 0   /   six paired runs at 512 x 384")
    fig.supxlabel("Block index   /   1.28 seconds per block", fontsize=10)
    fig.supylabel("Mean absolute RGB difference", fontsize=10)
    fig.savefig(root / "history.png", dpi=150)
    plt.close(fig)


def pulse(root):
    per = spatial(pd.read_csv(root / "regions.csv"))
    edge = seams(pd.read_csv(root / "seams.csv"))
    if set(zip(edge.pair, edge.arm, strict=True)) != {
        (p, a) for p in TRAJECTORIES for a in ARMS
    }:
        raise ValueError("Missing boundary pair")
    per.to_csv(root / "per-run.csv", index=False)
    edge.to_csv(root / "boundaries.csv", index=False)
    chart(root, per, edge)
    print(
        per.groupby(["arm", "block"])
        .median(numeric_only=True)[
            ["outside", "mouth", "face", "shirt", "background", "brightness"]
        ]
        .round(3)
        .to_string()
    )
    print(edge.groupby("arm").boundary.agg(["median", "max"]).round(3))


def body(root):
    records = read(root / "body.jsonl")
    data = {(r["pair"], r["arm"]): movement(r) for r in records}
    if len(records) != 30 or set(data) != {(p, a) for p in TRAJECTORIES for a in ARMS}:
        raise ValueError("Missing paired body motion")
    rows = []
    for (pair, arm), d in data.items():
        ref = data[pair, "joint"]
        row = {"pair": pair, "arm": arm}
        for region in ["head", "shoulder"]:
            x = d[region].loc[32:]
            y = ref[region].loc[32:]
            row[region] = x.median()
            row[region + "_count"] = x.count()
            row[region + "_delta"] = (x - y).abs().median()
            values = []
            flags = 0
            for k in range(32, 160, 32):
                t = k + int((89 + k) % 25 == 24)
                v = d.at[t, region]
                near = d.loc[k - 6 : k + 6, region].drop(t).median()
                if (
                    np.isfinite(v)
                    and np.isfinite(near)
                    and np.isfinite(ref.at[t, region])
                ):
                    values.append(v)
                    flags += int(v > 2 * near and v > ref.at[t, region] + 1)
            row[region + "_seams"] = len(values)
            row[region + "_flags"] = flags
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "motion.csv", index=False)
    print(
        frame.groupby("arm")[["head", "shoulder", "head_delta", "shoulder_delta"]]
        .median()
        .round(4)
    )
    print(
        frame.groupby("arm")[
            ["head_seams", "head_flags", "shoulder_seams", "shoulder_flags"]
        ].sum()
    )


def check_runs(log):
    keys = ["panel", "pair", "i"]
    if log.duplicated([*keys, "arm"]).any() or len(log) != 340:
        raise ValueError("Incomplete block log")
    matched = log.pivot(index=keys, columns="arm", values="digest")
    if matched.isna().any().any() or set(matched.columns) != set(ARMS):
        raise ValueError("Unmatched blocks")
    if not np.isfinite(log.ms).all() or log.ms.min() <= 0:
        raise ValueError("Invalid duration")
    for _, rows in log.groupby(["panel", "pair"]):
        first = rows.loc[rows.arm == "bounded"].sort_values("i")
        start = first[first.weights.map(bool)].i.min()
        hashes = rows.pivot(index="i", columns="arm", values="digest")
        if (
            not np.isfinite(start)
            or not hashes.loc[:start, list(LABELS)].nunique(axis=1).eq(1).all()
        ):
            raise ValueError("Display changed at or before the first cue")
        if rows.panel.iloc[0] == "pulse" and not hashes.loc[2:, "restore"].equals(
            hashes.loc[2:, "joint"]
        ):
            raise ValueError("History reset failed to recover identical frames")
        for a in ("restore", "selective", "uniform"):
            if (
                rows[rows.arm == a].sort_values("i").weights.tolist()
                != first.weights.tolist()
            ):
                raise ValueError("Cue timing mismatch")
    dual = log.arm.isin(["restore", "selective", "uniform"]) & log.weights.map(bool)
    if not (log.passes == dual.astype(int) + 1).all():
        raise ValueError("Unexpected counterfactual count")
    errors = log.loc[dual & (log.arm == "uniform"), "norm_error"]
    if errors.empty or not np.isfinite(errors).all() or errors.max() > 0.02:
        raise ValueError("Invalid uniform control")
    print("Largest relative norm error", errors.max())


def panel(root, restart=None):
    source = restart or root
    if not (source / "complete.json").is_file():
        raise ValueError("Missing completed restart job")
    if restart:
        if json.loads((root / "protocol.json").read_text()) != json.loads(
            (source / "protocol.json").read_text()
        ):
            raise ValueError("Mismatched protocol")
        a, b = [json.loads((f / "conditions.json").read_text()) for f in (root, source)]
        if any(
            a[key] != b[key]
            for key in ("worker_sha", "base_sha", "adapter_sha", "upstream_module_sha")
        ):
            raise ValueError("Different renderer or model")
    blocks = [r for r in read(root / "blocks.jsonl") if r["panel"] == "pulse"]
    blocks.extend(r for r in read(source / "blocks.jsonl") if r["panel"] == "restart")
    log = pd.DataFrame(blocks)
    check_runs(log)
    records = read(source.parent / (source.name + "-sc") / "metrics.jsonl")
    expected = {
        (p, s, a) for p in ("call02", "call07") for s in (0, 6, 16, 24) for a in ARMS
    }
    if (
        len(records) != 40
        or {(v["portrait"], v["shift"], v["method"]) for v in records} != expected
    ):
        raise ValueError("Incomplete paired restarts")
    pairs = reduce(records)
    agg = summary(pairs)
    for a in ARMS:
        df = log[(log.panel == "restart") & (log.arm == a)]
        if len(df) != 38 or not np.isfinite(df.ms).all() or df.ms.min() <= 0:
            raise ValueError("Incomplete restart timings")
        idx = agg.method == a
        for k, v in {
            "mean_ms": df.ms.mean(),
            "median_ms": df.ms.median(),
            "p95_ms": df.ms.quantile(0.95),
            "max_ms": df.ms.max(),
            "misses": (df.ms > 1280).sum(),
            "extra": (df.passes - 1).sum(),
        }.items():
            agg.loc[idx, k] = v
    print(
        agg[
            [
                "method",
                "mae50",
                "mae95",
                "capped50",
                "edge",
                "false",
                "quiet",
                "loss24",
                "miss",
                "jumps",
                "head",
                "shoulder",
                "p95_ms",
                "max_ms",
                "misses",
                "extra",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    pairs.to_csv(root / "pairs.csv", index=False)
    agg.to_csv(root / "summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--restart-dir", type=Path)
    args = parser.parse_args()
    pulse(args.folder)
    body(args.folder)
    panel(args.folder, args.restart_dir)
