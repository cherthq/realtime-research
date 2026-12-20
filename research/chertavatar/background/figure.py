"""Generate the per-portrait figure from paired.csv using Matplotlib."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .report import groups, paired


def main():
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.10, right=0.96, bottom=0.18, top=0.68, wspace=0.16)
    fig.text(
        0.034,
        0.885,
        "Local background change across eight portraits",
        weight="bold",
        size=17,
    )
    fig.text(
        0.034,
        0.795,
        "One 61-second call per portrait and setting. Lower values mean less change from the opening.",
        size=10,
    )
    data = groups()
    for ax, (width, packet) in zip(
        axes, [(512, 16), (512, 32), (640, 32)], strict=True
    ):
        rows = data[width, packet, "drift1"]
        values, _ = paired(rows, "rms")
        x, y = values.T
        ys = range(len(rows))
        ax.hlines(ys, y, x, color="#b9c4cb", lw=2)
        ax.scatter(x, ys, color="#b45221", label="Two steps", s=30, zorder=3)
        ax.scatter(
            y, ys, color="#126293", label="Two steps + mix", s=29, zorder=4, marker="D"
        )
        ax.set_title(
            f"{width} × {width * 3 // 4}   ·   {packet} frames   ·   {1 - y.mean() / x.mean():.0%} less",
            fontsize=10.5,
            loc="left",
            pad=11,
        )
        ax.set_yticks(ys, [f"#{p[-2:]}" for p in sorted(rows)])
        ax.set_ylim(len(rows) - 0.5, -0.5)

        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2e6eb")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=9)
    axes[0].set_xlim(left=0)
    axes[0].set_ylabel("Portrait", fontsize=10)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.957),
        frameon=False,
        ncol=2,
    )
    fig.text(
        0.51,
        0.038,
        "Spatial RMS difference in 8-bit color levels, after removing the mean color shift",
        ha="center",
        size=10,
    )
    fig.savefig(Path(__file__).with_name("portraits.png"), dpi=140, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
