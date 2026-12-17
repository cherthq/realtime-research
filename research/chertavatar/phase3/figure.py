"""Draw the paired timing and motion checks directly from the numeric release."""

import argparse
import math
from pathlib import Path

import pandas as pd

from . import report

NAVY = "#203d57"
TEAL = "#00765f"
RUST = "#a85012"
GRID = "#d5e0e8"


def draw(root):
    root = root / "repeat"
    speed = report.replication(root)["render"]
    bounds = pd.read_csv(root / "seams.csv")
    joined = bounds[bounds["mode"] == "block"].pivot(
        index=["key", "shift", "t"], columns="method", values="max9"
    )
    changes = (joined.joint - joined.checkpoint).sort_values()
    names = {
        "native": "Original block",
        "checkpoint": "Saved midpoint",
        "exact": "Exact replay",
        "joint": "Join + lighting",
    }
    if (
        speed.p95.max() > 1200
        or changes.isna().any()
        or changes.abs().max() > 4
        or len(changes) != 64
        or speed.blocks.nunique() != 1
    ):
        raise ValueError("Check the axes and paired panel")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 424" role="img" aria-labelledby="heading info">',
        '<title id="heading">The cost of checkpointing and the size of the remaining jumps</title>',
        f'<desc id="info">On one H100, the combined decoder takes {speed.loc["joint", "p50"]:.0f} ms per 32 ticks at the median. The peak change fell on {(changes < 0).sum()} of {len(changes)} raw video joins.</desc>',
        '<rect width="1180" height="424" rx="10" fill="white"/>',
        '<style>text{font-family:"Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}</style>',
    ]

    def text(x, y, message, *, size=16, color=NAVY, align="start", bold=False):
        svg.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
            f'font-weight="{700 if bold else 400}" text-anchor="{align}">{message}</text>'
        )

    def line(x, y, u, v, color=GRID, width=1):
        svg.append(
            f'<path d="M{x:.2f} {y:.2f}L{u:.2f} {v:.2f}" stroke="{color}" stroke-width="{width}"/>'
        )

    def heading(x, mark, title, caption):
        svg.append(
            f'<rect x="{x}" y="21" width="28" height="28" rx="4" fill="{NAVY}"/>'
        )
        text(x + 14, 41, mark, align="middle", size=19, color="white", bold=True)
        text(x + 39, 42, title, size=21, bold=True)
        text(x, 78, caption)

    line(612, 18, 612, 402)
    heading(
        25,
        "a",
        "Render time per 32 ticks",
        f"{int(speed.blocks.iloc[0])} blocks per method on one warmed H100 at 512 × 384",
    )
    heading(
        638,
        "b",
        "Largest change around each join",
        "Join + lighting minus saved midpoint, nine transitions",
    )
    left, right = 167, 585

    def ms(value):
        return left + (right - left) * value / 1200

    for tick in range(0, 1201, 300):
        x = ms(tick)
        line(x, 106, x, 324)
        text(x, 347, f"{tick:,}", align="middle", size=14)
    for i, (key, name) in enumerate(names.items()):
        y = 139 + i * 52
        fill = TEAL if key == "joint" else NAVY
        text(26, y + 5, name, size=15, bold=key == "joint", color=fill)
        mid = speed.loc[key, "p50"]
        tail = speed.loc[key, "p95"]
        line(left, y, ms(mid), y, fill, 12)
        line(ms(mid), y, ms(tail), y, fill, 2)
        line(ms(tail), y - 8, ms(tail), y + 8, fill, 2)
        text(
            min(ms(mid), right - 48),
            y - 14,
            f"{mid:,.0f} / {tail:,.0f}",
            color=fill,
            align="middle",
            size=15,
            bold=True,
        )
    text(25, 385, "Bar shows median. Whisker shows p95. Times in ms.", size=16)

    upper = max(1, math.ceil(2 * changes.max()))
    lower = min(-2, math.floor(2 * changes.min()))

    def height(v):
        return 106 + (upper - 2 * v) * 218 / (upper - lower)

    for step in range(upper, lower - 1, -1):
        tick = step / 2
        y = height(tick)
        line(692, y, 1151, y, NAVY if not tick else GRID)
        text(679, y + 4, f"{tick:g}", align="end", size=14)
    for i, val in enumerate(changes):
        x = 692 + (i + 0.5) * 459 / len(changes)
        line(x, height(0), x, height(val), TEAL if val < 0 else RUST, 5.7)
    text(
        922,
        347,
        "Matched joins, sorted by change in luma step",
        align="middle",
        size=14,
    )
    text(639, 385, f"{(changes < 0).sum()} lower peaks", color=TEAL, bold=True)
    text(801, 385, f"{(changes > 0).sum()} higher", color=RUST, bold=True)
    text(1151, 385, f"Median difference {changes.median():+.2f}", align="end")
    svg.append("</svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, default=report.HERE)
    root = parser.parse_args().dest
    (root / "results.svg").write_text(draw(root), encoding="utf-8", newline="\n")
