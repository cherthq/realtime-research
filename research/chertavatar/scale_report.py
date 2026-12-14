"""Read private CPU tracks and timing logs. No media is exported."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase1 import read, reduce, summary


def cycles(data):
    if len(data) != 3840 or [(s["i"], s["j"]) for s in data] != [
        divmod(i, 8) for i in range(3840)
    ]:
        raise ValueError("Expected 480 ordered blocks with eight samples per block")
    y = np.array([v["y"] for v in data])
    rgb = np.array([v["shirt"] for v in data])
    color = rgb[:, [0, 2]] - rgb[:, [1]]

    def deviation(a, s):
        return np.median(a[s], axis=0) - np.median(a[40:400], axis=0)

    out = []
    for i in range(96):
        s = slice(40 * i, 40 * i + 40)
        band = pd.DataFrame(data[s])
        out.append(
            dict(
                cycle=i,
                seconds=6.4 * i,
                luma=deviation(y, s),
                rgb=np.linalg.norm(deviation(rgb, s)),
                chroma=np.linalg.norm(deviation(color, s)),
                valid=band.gap.count(),
                opened=(band.gap > 0.08).sum(),
                **{k: band[k].median() for k in ("head", "torso", "edge", "corr")},
            )
        )
    return pd.DataFrame(out)


def drift(root):
    reference = json.loads((root / "two/protocol.json").read_text())
    test = json.loads((root / "scale512/protocol.json").read_text())
    assert all(
        reference[k] == test[k]
        for k in ("seed", "who", "audio", "steps", "silence", "n")
    )
    assert json.loads((root / "scale512/long.json").read_text())["verified"] == 20
    logs = []
    for label, folder in [("original", "reftrack"), ("bounded", "scale512-sc")]:
        d = cycles(read(root / folder / "tracks.jsonl"))
        d["method"] = label
        logs.append(d)
        silence = d.iloc[41:49]
        voice = d.loc[(d.cycle >= 1) & ~d.cycle.between(40, 49)]
        print(
            label,
            "luma/RGB max",
            d.luma.abs().max().round(3),
            d.rgb.max().round(3),
            "late chroma",
            d.chroma.iloc[-9:].median().round(3),
            "open/valid",
            silence.opened.sum(),
            silence.valid.sum(),
            "motion",
            voice[["head", "torso"]].median().round(3).to_dict(),
            "early/late face corr",
            d["corr"].iloc[1:10].median().round(3),
            d["corr"].iloc[-9:].median().round(3),
        )
    paired = pd.concat(logs, ignore_index=True)
    paired.to_csv(root / "stability.csv", index=False)
    return paired


def plot(c, root):
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(4, 1, sharex=True, figsize=(10, 7.4), layout="constrained")
    for ax, k, label in zip(
        axs,
        ["luma", "rgb", "corr", "torso"],
        [
            "Brightness shift",
            "Shirt RGB distance",
            "Face crop correlation",
            "Torso flow (px)",
        ],
        strict=True,
    ):
        ax.axvspan(256, 320, color="#e2e7ed", label="Silent input")
        for key, stroke in [("original", "#805aae"), ("bounded", "#08766e")]:
            d = c[c.method == key]
            ax.plot(d.seconds + 3.2, d[k], color=stroke, lw=1.5, label=key.capitalize())
        ax.set_ylabel(label, fontsize=9)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.16)
        ax.set_xlim(0, 614.4)
    axs[0].set_ylim(top=11)
    axs[0].legend(ncol=3, frameon=False, loc="upper center")
    axs[-1].set_xlabel("Generated time (seconds)")
    fig.suptitle("ChertAvatar   /   512 × 384   /   one repeated 6.4-second recording")
    fig.savefig(root / "stability.png", dpi=150)
    plt.close(fig)


def times(folder):
    df = pd.DataFrame(read(folder / "blocks.jsonl"))
    data = json.loads((folder / "protocol.json").read_text())
    if len(df) != data["n"] + 20 or not np.isfinite(df.ms).all() or (df.ms <= 0).any():
        raise ValueError("Missing or invalid block times")
    rows = []
    for tag, arm, limit in [
        ("short", "joint", 20),
        ("short", "bounded", 20),
        ("long", "bounded", 480),
    ]:
        if limit > data["n"]:
            continue
        part = df[(df.arm == arm) & (df.i < limit)]
        if part.i.tolist() != list(range(limit)):
            raise ValueError(f"Unmatched {arm} block order")
        rows.append(
            {
                "width": data["width"],
                "panel": tag,
                "method": arm,
                "blocks": limit,
                "median": part.ms.median(),
                "p95": part.ms.quantile(0.95),
                "worst": part.ms.max(),
                "paired_ready": part.ms.iloc[0],
                "misses": (part.ms > 1280).sum(),
                "updates": part.weights.map(bool).sum(),
                "peak_mib": part.peak_mib.max(),
                "free_mib": part.free_mib.min(),
            }
        )
    return pd.DataFrame(rows)


def validate(root, w, panel):
    folder = root / f"scale{w}"
    meta = json.loads((folder / "protocol.json").read_text())
    control = json.loads((root / "two/protocol.json").read_text())
    n = 480 if w == 512 else 20
    if any(meta[k] != control[k] for k in ("audio", "who", "steps", "seed", "silence")):
        raise ValueError("Unmatched reference workload")
    info = json.loads((folder / "conditions.json").read_text())["info"]
    if (
        info["precision"] != "torch.bfloat16"
        or meta["steps"] != 2
        or meta["unit"] != (w // 32) * (w * 3 // 128)
    ):
        raise ValueError("Precision, sampler or token geometry mismatch")
    shape = info["geometry"]
    if (
        (shape["width"], shape["height"], shape["fps"]) != (w, w * 3 // 4, 25)
        or meta["width"] != w
        or meta["n"] != n
    ):
        raise ValueError("Resolution or duration mismatch")
    if (
        json.loads((folder / "complete.json").read_text())["pairs"] != 8
        or json.loads((root / f"scale{w}-sc" / "complete.json").read_text())["samples"]
        != 8 * n
    ):
        raise ValueError("Incomplete study")
    expected = {
        (who, shift, arm)
        for who in ("call07", "call02")
        for shift in (0, 6, 16, 24)
        for arm in ("joint", "bounded")
    }
    if (
        len(panel) != len(expected)
        or {(r["portrait"], r["shift"], r["method"]) for r in panel} != expected
    ):
        raise ValueError("Unmatched restart panel")
    for r in panel:
        if (
            len(r["ms"]) != (r["offset"] + len(r["gaps"]) + 31) // 32
            or not np.isfinite(r["ms"]).all()
            or min(r["ms"]) <= 0
        ):
            raise ValueError("Missing restart measurements")


def plot_costs(costs, metrics, root):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.25), layout="constrained")
    cpu = costs[costs.panel == "short"].sort_values("width")
    for ax, t, label, k1, k2 in [
        (axes[0], cpu, "Render time per 1.28 s block (ms)", "median", "p95"),
        (
            axes[1],
            metrics.sort_values("width"),
            "Absolute opening error (ms)",
            "mae50",
            "mae95",
        ),
    ]:
        for offset, arm, color, legend in [
            (-0.19, "joint", "#805aae", "Original"),
            (0.19, "bounded", "#08766e", "Bounded"),
        ]:
            s = t[t.method == arm]
            x = np.arange(len(s))
            ax.bar(x + offset, s[k1], 0.34, label=legend, color=color)
            ax.scatter(
                x + offset,
                s[k2],
                marker="_",
                s=230,
                linewidths=2,
                color="#172d3d",
                label="p95" if arm == "bounded" else None,
                zorder=3,
            )
            ax.set_xticks(x, [f"{w} x {w * 3 // 4}" for w in s.width])
        ax.set_title(label, loc="left", fontsize=11)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        ax.margins(y=0.22)
    axes[0].axhline(1280, color="#aa5932", lw=1, ls="--")
    axes[1].axhline(100, color="#aa5932", lw=1, ls="--")
    axes[0].set_ylim(0, 1550)
    axes[0].legend(frameon=False, ncol=3, fontsize=8, loc="upper left")
    fig.suptitle(
        "Medians   /   20 blocks per setting   /   8 restarts from one recording",
        fontsize=12,
    )
    fig.savefig(root / "resolution.png", dpi=145)
    plt.close(fig)


def run(root, widths):
    c = drift(root)
    plot(c, root)
    metrics = []
    costs = []
    outputs = []
    for w in widths:
        folder = root / f"scale{w}"
        costs.append(times(folder))
        cpu = root / f"scale{w}-sc"
        panel = read(cpu / "metrics.jsonl")
        validate(root, w, panel)
        d = reduce(panel)
        d["width"] = w
        outputs.append(d)
        agg = summary(d)
        agg["width"] = w
        sample = pd.DataFrame(read(cpu / "tracks.jsonl")[:160])
        agg.loc[agg.method == "bounded", "bounded_edge"] = sample.edge.median()
        agg.loc[agg.method == "bounded", "bounded_corr"] = sample["corr"].median()
        for arm in ("joint", "bounded"):
            ms = [ms for row in panel if row["method"] == arm for ms in row["ms"]]
            sel = agg.method == arm
            agg.loc[sel, "panel_blocks"] = len(ms)
            agg.loc[sel, "panel_median"] = np.median(ms)
            agg.loc[sel, "panel_p95"] = np.percentile(ms, 95)
            agg.loc[sel, "panel_max"] = max(ms)
            agg.loc[sel, "panel_misses"] = sum(m > 1280 for m in ms)
        metrics.append(agg)
    a = pd.concat(costs, ignore_index=True)
    b = pd.concat(metrics, ignore_index=True)
    pd.concat(outputs, ignore_index=True).to_csv(root / "scale-pairs.csv", index=False)
    plot_costs(a, b, root)
    a.to_csv(root / "scale-cost.csv", index=False)
    b.to_csv(root / "scale-quality.csv", index=False)
    print(a.round(2).to_string(index=False))
    print(
        b[
            [
                "width",
                "method",
                "mae50",
                "mae95",
                "loss24",
                "false",
                "quiet",
                "jumps",
                "miss",
                "bounded_edge",
                "panel_p95",
                "panel_misses",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("widths", type=int, nargs="*", default=[512, 640, 768])
    args = cli.parse_args()
    run(args.root, args.widths)
