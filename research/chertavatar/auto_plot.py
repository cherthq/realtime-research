"""Private diagnostic figures. Summary rows use the same presentation masks as the study."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase1 import read


def make_axes(head, sub, n, foot):
    fig, axes = plt.subplots(n, 1, figsize=(10.6, 2 * n + 2.4), sharex=True)
    fig.subplots_adjust(left=0.10, right=0.96, bottom=0.15, top=0.82, hspace=0.43)
    fig.patch.set_facecolor("#fbfbfa")
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", c="#e9ecee")
        ax.tick_params(length=0, pad=5, labelsize=9)
        ax.set_axisbelow(True)
    fig.text(0.057, 0.943, head, fontsize=17, weight="bold", color="#192c42")
    fig.text(0.057, 0.90, sub, fontsize=10, color="#354f63")
    fig.text(0.057, 0.022, foot, fontsize=9, color="#354f63")
    return fig, axes


def exposure(root):
    d = pd.read_csv(root / "a14rate" / "screen.csv")
    fig, axes = make_axes(
        "Brightness stability in three 10-minute replays",
        "Average brightness per 6.4 s cycle relative to the early scene, in 8-bit levels. Shading marks inserted silence.",
        3,
        "One static portrait per replay. Both curves use the same 24 FPS frames. The call02 blackout is visible in the raw output.",
    )
    for ax, k in zip(
        axes, ["call07-170911", "call07-170912", "call02-170912"], strict=True
    ):
        g = d[d.label == k + "-smooth"]
        ix = g.k // 160
        ax.axvspan(256, 320, color="#eef1f5")
        for field, c, label in [
            ("mean", "#b45338", "Original"),
            ("post_mean", "#007874", "Smooth correction"),
        ]:
            y = g[field].groupby(ix).median() - g[field][ix.between(1, 9)].median()
            ax.plot(y.index * 6.4 + 3.2, y, lw=1.8, c=c, label=label)
        ax.set_title(
            k.replace("-", "   /   seed "), loc="left", fontsize=10, weight="bold"
        )
        ax.set_xlim(0, 614.4)
        if k.startswith("call07"):
            ax.set_ylim(-23, 12)
    axes[0].legend(ncol=2, loc="lower left", frameon=False, fontsize=9)
    axes[-1].set_xlabel("Seconds", fontsize=10)
    fig.savefig(root / "exposure.png", dpi=160)
    plt.close(fig)


def recovery(root):
    df = pd.DataFrame(read(root / "a14fade-sc" / "tracks.jsonl"))
    fig, axes = make_axes(
        "Replaying two blackouts during silence",
        "Estimated frame brightness on a 0–255 scale. Each line follows a different history after the first detected drop.",
        2,
        "Two selected failures. The earlier trigger was designed after viewing the clips. No human rating or phone latency test.",
    )
    for ax, who in zip(axes, ["call02", "call07"], strict=True):
        for arm, label, c in [
            ("control", "Unchanged", "#b45338"),
            ("last", "Last history", "#496aa0"),
            ("early", "Earlier trigger", "#007874"),
        ]:
            y = np.concatenate(df[(df.who == who) & (df.arm == arm)].luma.to_list())
            k = np.arange(32 * 200, 32 * 260)
            keep = (89 + k) % 25 != 24
            ax.axhspan(0, 32, color="#f4ede7", alpha=0.4)
            ax.plot(k[keep] / 25, y[keep], lw=1.8, color=c, label=label)
        ax.set_title(
            {
                "call02": "call02  /  Original renderer",
                "call07": "call07  /  Rejected face protection experiment",
            }[who],
            loc="left",
            fontsize=10,
            weight="bold",
        )
        ax.set_xlim(256, 320)
        ax.set_ylim(0, 172)
    axes[0].legend(ncol=3, loc="lower left", frameon=False, fontsize=9)
    axes[-1].set_xlabel("Seconds", fontsize=10)
    fig.savefig(root / "recovery.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--recovery", action="store_true")
    args = p.parse_args()
    exposure(args.root)
    if args.recovery:
        recovery(args.root)
