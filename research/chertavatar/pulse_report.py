"""Summarize independent trajectories before pooling repeated observations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from phase1 import read, reduce, summary

ARMS = ("joint", "bounded", "video", "mouth")
NAMES = {
    "bounded": "Both streams",
    "video": "Video only",
    "mouth": "Lower face",
    "denoiser_only": "Generation only",
    "decoder_delta": "Decoder difference",
}
TRAJECTORIES = {f"{p}-{s}" for p in ("call02", "call07") for s in range(170910, 170913)}
COLUMNS = ["mae", "mouth", "face", "background", "shirt", "outside", "brightness"]


def aggregate(frames):
    if set(frames.pair) != TRAJECTORIES or not np.isfinite(frames[COLUMNS]).all().all():
        raise ValueError("Incomplete frame observations")
    expected = {
        (p, i, a)
        for p in TRAJECTORIES
        for i in range(5)
        for a in NAMES
        if i == 1 or a in ARMS
    }
    groups = frames.groupby(["pair", "block", "arm"])
    if set(groups.groups) != expected or any(
        sorted(b.tick) != list(range(32)) for _, b in groups
    ):
        raise ValueError("Invalid trajectory or frame sequence")
    per = groups[COLUMNS].mean().reset_index()
    return per, per.groupby(["block", "arm"])[COLUMNS].median().reset_index()


def plot(frames, folder):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 5.8), layout="constrained", sharex=True)
    for ax, (k, label) in zip(
        axes.flat,
        [
            ("mouth", "Mouth"),
            ("face", "Rest of face"),
            ("shirt", "Shirt patch"),
            ("background", "Background patch"),
        ],
        strict=True,
    ):
        for arm, col in zip(ARMS[1:], ["#A54528", "#6A5CA5", "#017568"], strict=True):
            subset = frames[frames.arm == arm]
            trace = subset.groupby(["block", "tick"])[k].median()
            ax.plot(np.arange(160) * 0.04, trace, color=col, label=NAMES[arm], lw=1.5)
        ax.set_title(label, loc="left", fontsize=10)
        ax.set_xlim(0, 6.4)
        ax.set_ylim(bottom=0)
        ax.axvspan(0.96, 1.28, color="#ecd098", alpha=0.55, label="Cue cell")
        for x in range(1, 5):
            ax.axvline(1.28 * x, lw=0.6, c="#a2a2a2", ls="--")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
    fig.supxlabel("Generated time in seconds", fontsize=10)
    fig.supylabel("Mean absolute RGB difference (0 to 255)", fontsize=10)
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle(
        "One quiet cell and four uncued blocks   /   median of six paired trajectories",
        fontsize=13,
    )
    fig.savefig(folder / "pulse.png", dpi=150)
    plt.close(fig)


def region_results(folder):
    checks = read(folder / "restore.jsonl")
    if (
        len(checks) != 6
        or {r["pair"] for r in checks} != TRAJECTORIES
        or any(r["original"] != r["restored"] for r in checks)
    ):
        raise ValueError("History restoration missing or failed")
    frames = pd.read_csv(folder / "regions.csv")
    per, pooled = aggregate(frames)
    per.to_csv(folder / "by-pair.csv", index=False)
    pooled.to_csv(folder / "by-block.csv", index=False)
    print(pooled.round(3).to_string(index=False))
    plot(frames, folder)


def restart_results(folder):
    rows = read(folder.parent / (folder.name + "-sc") / "metrics.jsonl")
    expected = {
        (p, s, a) for p in ["call07", "call02"] for s in (0, 6, 16, 24) for a in ARMS
    }
    if (
        len(rows) != len(expected)
        or {(r["portrait"], r["shift"], r["method"]) for r in rows} != expected
    ):
        raise ValueError("Incomplete restart comparisons")
    pairs = reduce(rows)
    metrics = summary(pairs)
    for arm in ARMS:
        ms = [m for r in rows if r["method"] == arm for m in r["ms"]]
        if len(ms) != 38 or not np.isfinite(ms).all() or min(ms) <= 0:
            raise ValueError("Invalid timing or sample count")
        row = metrics.method == arm
        metrics.loc[row, "median_ms"] = np.median(ms)
        metrics.loc[row, "p95_ms"] = np.quantile(ms, 0.95)
        metrics.loc[row, "misses"] = sum(x > 1280 for x in ms)
    metrics.to_csv(folder / "summary.csv", index=False)
    pairs.to_csv(folder / "pairs.csv", index=False)
    print(
        metrics[
            [
                "method",
                "mae50",
                "mae95",
                "capped50",
                "loss24",
                "false",
                "quiet",
                "miss",
                "jumps",
                "head",
                "shoulder",
                "p95_ms",
                "misses",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    region_results(args.folder)
    restart_results(args.folder)
