"""Rebuild compact figures from numeric results. No dependency on private media."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from phase4.figure import A, B, INK, NOTE, SUB, line, text

from .evidence import HERE


def page(title, description, eyebrow, height):
    from html import escape

    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{height}" viewBox="0 0 1120 {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
        f'<rect width="1120" height="{height}" fill="white"/>',
        "<style>text{paint-order:stroke;stroke:white;stroke-width:4;stroke-linejoin:round}</style>",
        '<g font-family="Arial, Helvetica, sans-serif">',
        text(40, 42, eyebrow, 15, A, weight=700),
        text(40, 86, title, 32, weight=700),
    ]


def end(parts):
    return "\n".join([*parts, "</g>", "</svg>", ""])


def speed(d):
    title = "Four denoising steps, about half the render time"
    svg = page(
        title,
        "Measured comparisons between eager and optimized computation on one H100. Both axes start at zero. Interval ends show the 95th percentile.",
        "CHERTAVATAR   /   RENDERER STUDY   ·   512 × 384   ·   ONE H100",
        634,
    )
    svg.extend(
        [
            text(
                40,
                122,
                "Each row compares the same inputs, schedule and output. Endpoints are the median and 95th percentile.",
                18,
                SUB,
            ),
            text(40, 174, "A. One full block", 21, INK, weight=700),
            text(1078, 174, "32 ticks    /    1,280 ms budget", 17, SUB, "end"),
        ]
    )
    for tag, label, y, group, n, limit in [
        ("whole02", "", 222, "ms", 120, 1280),
        ("mixsplit", "First", 443, "front", 192, 640),
        ("mixsplit", "Second", 532, "back", 192, 640),
    ]:
        f = d[d.job.eq(tag)]
        if (
            len(f) != n
            or f.duplicated(["key", "i"]).any()
            or not f[["rgb", "state"]].eq(1).all().all()
        ):
            raise ValueError("Invalid or non-identical pairing")
        xlim = 1370 if limit == 1280 else 1130

        def x(value):
            return 270 + value * 705 / xlim

        if group != "back":
            tick = limit // 4
            if group == "front":
                svg.extend(
                    [
                        line(40, 341, 1080, 341),
                        text(
                            40,
                            382,
                            "B. Two independently timed packets",
                            21,
                            INK,
                            weight=700,
                        ),
                        text(
                            1078,
                            382,
                            "16 ticks each    /    640 ms budget",
                            17,
                            SUB,
                            "end",
                        ),
                    ]
                )
            for t in range(0, xlim, tick):
                if t > limit:
                    continue
                svg.extend(
                    [
                        line(
                            x(t),
                            y - 20,
                            x(t),
                            y + (43 if group == "ms" else 134),
                            NOTE if t == limit else "#e3e9ef",
                            1.6 if t == limit else 1,
                        ),
                        text(
                            x(t), y - 26, t, 14, NOTE if t == limit else SUB, "middle"
                        ),
                    ]
                )
        for k, mode, color, yy in [("a", "Eager", A, y), ("b", "Optimized", B, y + 33)]:
            ms = f[f"{k}_{group}"]
            med, top = np.quantile(ms, [0.5, 0.95])
            if not (0 < med <= top < xlim):
                raise ValueError("Recompute axis")
            svg.extend(
                [
                    text(40, yy + 5, label, 17, INK, weight=700)
                    if k == "a" and label
                    else "",
                    text(236, yy + 5, mode, 17, SUB, "end"),
                    f'<rect x="270" y="{yy - 8}" width="{x(med) - 270:.2f}" height="16" rx="2" fill="{color}"/>',
                    line(x(med), yy, x(top), yy, color, 2),
                    line(x(top), yy - 6, x(top), yy + 6, color, 2),
                    text(
                        x(top) + 10,
                        yy + 6,
                        f"{med:,.0f}  /  {top:,.0f} ms",
                        16,
                        color,
                        weight=700,
                    ),
                ]
            )
        if tag == "whole02":
            svg.append(
                text(
                    40,
                    305,
                    "120 paired blocks across ten portraits. All optimized frames and final states matched the originals.",
                    17,
                    SUB,
                )
            )
    svg.append(
        text(
            40,
            610,
            "192 paired blocks across eight portraits. Both packets met their deadline on every optimized block.",
            17,
            SUB,
        )
    )
    if (d[d.job == "mixsplit"][["b_front", "b_back"]] > 640).any().any():
        raise ValueError("Deadline claim no longer holds")
    return end(svg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", nargs="?", type=Path, default=HERE)
    a = p.parse_args()
    (a.root / "speed.svg").write_text(
        speed(pd.read_csv(a.root / "timings.csv")), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
