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

        def x(value, xlim=xlim):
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


def timing(root, names):
    """Plot observed windows only. Break the line at measurements without speech."""
    svg = page(
        "Audio boundaries and lip timing over 80 seconds",
        "Absolute clock position is preserved across every ten-second window. "
        "Positive signed offsets mean the corresponding mouth movement was later than the sound.",
        "CHERTAVATAR   /   OFFLINE CONTROL   ·   AVATAR-FOREVER   ·   768 × 512",
        638,
    )
    svg.extend(
        [
            text(
                40,
                119,
                "Same recorded sound, reference and noise within each pair. Positive offsets mean the mouth moved later.",
                18,
                SUB,
            ),
            line(42, 159, 82, 159, A, 3.5),
            text(96, 165, "Original proportional allocation", 18, A, weight=700),
            line(413, 159, 453, 159, B, 3.5),
            text(466, 165, "Fixed seven-tick lead", 18, B, weight=700),
            text(1076, 165, "SyncNet offset · 40 ms grid", 17, SUB, "end"),
        ]
    )
    if not 0 < len(names) <= 2:
        raise ValueError("Expected one or two comparisons")
    for index, (tag, caption) in enumerate(names):
        panel = pd.read_csv(root / (tag + ".csv")).set_index("rule")
        lag = pd.read_csv(root / (tag + "_lag.csv"))
        p = lag[lag.injected.eq(0)].pivot(index="at", columns="job", values="lag_ms")
        if p.index.tolist() != list(range(0, 2000, 250)):
            raise ValueError("Missing timing window")
        left = 110 + index * 534
        width = 417 if len(names) == 2 else 943

        def y(v):
            return 352 - v * 0.52

        def xpos(j, left=left, width=width):
            return left + width * j / 7

        svg.append(text(left - 69, 205, caption, 20, weight=700))
        for value in (-240, -160, -80, 0, 80, 160, 240):
            top = y(value)
            svg.append(
                line(
                    left - 7,
                    top,
                    left + width + 7,
                    top,
                    SUB if value == 0 else "#dbe3eb",
                    1.2,
                )
            )
            tick = "0" if not value else f"{value:+d}".replace("-", "−")
            svg.append(text(left - 18, top + 5, tick, 16, SUB, "end"))
        for j in range(8):
            svg.append(text(xpos(j), 506, j * 10, 16, SUB, "middle"))
        svg.append(
            text(
                left + width / 2,
                536,
                "Start of 10-second section (s)",
                17,
                SUB,
                "middle",
            )
        )
        traces = [("stock", A), ("seven", B)]
        for rule, c in traces:
            current = p[panel.at[rule, "job"]]
            prev = None
            for j, lag_ms in enumerate(current):
                if pd.isna(lag_ms):
                    prev = None
                    continue
                x = xpos(j)
                z = y(float(lag_ms))
                if prev is not None:
                    svg.append(line(*prev, x, z, c, 3.3))
                prev = (x, z)
        for j in range(8):
            for rule, c in traces:
                v = p[panel.at[rule, "job"]].iloc[j]
                if pd.isna(v):
                    continue
                x = xpos(j)
                z = y(v)
                if rule == "stock":
                    svg.append(
                        f'<circle cx="{x}" cy="{z}" r="6.4" fill="white" stroke="{c}" stroke-width="3"/>'
                    )
                else:
                    svg.append(
                        f'<rect x="{x - 4.2}" y="{z - 4.2}" width="8.4" height="8.4" fill="{c}"/>'
                    )
    svg.extend(
        [
            line(40, 558, 1080, 558),
            text(
                40,
                589,
                "Each point uses one decoded video section. Gaps mean no reliable estimate. Units on the left are milliseconds.",
                17,
                SUB,
            ),
            text(
                40,
                615,
                "The fixed rule preserves a constant lead until the final partial block. This test excludes network and phone playback.",
                17,
                SUB,
            ),
        ]
    )
    return end(svg)


def exposures(d):
    """Show each paired rollout, especially failures hidden by aggregate numbers."""
    from .validation import COHORT

    rows = d[d.group != "dev"].sort_values(["group", "key"], ascending=[False, True])
    if len(rows) != 8 or set(zip(rows.key, rows.seed, rows.group, strict=True)) != {
        x for x in COHORT if x[2] != "dev"
    }:
        raise ValueError("Need all eight transfer pairs")
    svg = page(
        "Brightness recovery and motion vary by portrait",
        "Seconds below half light with and without correction, fraction of blocks touched, and remaining shoulder displacement relative to the unmodified split renderer.",
        "CHERTAVATAR   /   LONG SESSIONS   ·   EIGHT PAIRS   ·   30 MINUTES PER RUN",
        736,
    )
    svg.extend(
        [
            text(
                40,
                122,
                "Same four-step renderer, speech loop and random draws within each pair. No restarts during a run.",
                18,
                SUB,
            ),
            text(40, 170, "Portrait", 18, weight=700),
            text(255, 170, "Seconds below half light", 18, anchor="middle", weight=700),
            text(512, 170, "Blocks treated", 18, anchor="middle", weight=700),
            text(885, 170, "Shoulder motion retained", 18, anchor="middle", weight=700),
            text(40, 198, "Seed", 16, SUB),
            text(231, 198, "Original", 16, A, "end"),
            text(361, 198, "Guarded", 16, B, "end"),
            text(512, 198, "% of 1,407", 16, SUB, "middle"),
            line(40, 214, 1080, 214),
        ]
    )
    lags = [(744, 8, "320 ms"), (883, 32, "1.28 s"), (1022, 64, "2.56 s")]
    for x, _, label in lags:
        svg.append(text(x, 198, label, 16, SUB, "middle"))
    for i, r in enumerate(rows.itertuples()):
        y = 248 + i * 46 + (16 if i >= 4 else 0)
        if i == 4:
            svg.append(line(40, y - 36, 1080, y - 36))
        fraction = r.actions / r.blocks
        svg.extend(
            [
                text(40, y, r.key[-2:], 19, weight=700),
                text(80, y, "shared" if i < 4 else "new", 15, SUB),
                text(231, y, f"{r.dark_a:.2f}", 19, A, "end"),
                text(361, y, f"{r.dark_b:.2f}", 19, B, "end", 700),
                line(418, y - 6, 547, y - 6, "#e3ebef", 9),
                line(418, y - 6, 418 + 129 * fraction, y - 6, A, 9),
                text(633, y, f"{fraction:.1%}", 17, INK, "end"),
            ]
        )
        for x, lag, _ in lags:
            amount = getattr(r, "movement_" + str(lag))
            ok = 0.95 <= amount <= 1.15
            if not ok:
                svg.append(
                    f'<rect x="{x - 48}" y="{y - 24}" width="96" height="34" rx="6" fill="#fae4d8"/>'
                )
            svg.append(
                text(
                    x,
                    y,
                    f"{amount:.1%}",
                    18,
                    INK if ok else NOTE,
                    "middle",
                    400 if ok else 700,
                )
            )
    svg.extend(
        [
            line(40, 625, 1080, 625),
            text(
                40,
                658,
                "Half light means 50% of the original run’s opening median. A treated block had at least one correction.",
                17,
                SUB,
            ),
            text(
                40,
                686,
                "Shaded values fall outside the 95–115% target for median net displacement on mutually lit stretches.",
                17,
                SUB,
            ),
            text(
                40,
                714,
                "Four portraits share the discovery seed. Each of the other four uses a different seed.",
                17,
                SUB,
            ),
        ]
    )
    return end(svg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", nargs="?", type=Path, default=HERE)
    a = p.parse_args()
    if (a.root / "durability.csv").exists():
        (a.root / "recovery.svg").write_text(
            exposures(pd.read_csv(a.root / "durability.csv")),
            encoding="utf-8",
            newline="\n",
        )
    if (a.root / "anchor.csv").exists():
        names = [("anchor", "A. Initial portrait and seed")]
        if (a.root / "second.csv").exists():
            names.append(("second", "B. Other portrait and seed"))
        (a.root / "alignment.svg").write_text(
            timing(a.root, names), encoding="utf-8", newline="\n"
        )

    (a.root / "speed.svg").write_text(
        speed(pd.read_csv(a.root / "timings.csv")), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
