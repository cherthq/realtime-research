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


def cuts(root):
    d = pd.read_csv(root / "unheard_details.csv")
    d = d[(d.cohort == "transfer") & (d.mirror == 0)]
    by = d.pivot_table(index="portrait", columns="mode", values="mae")
    t = pd.read_csv(root / "unheard_time.csv")
    time = t[t.mirror == 0].pivot_table(index="tick", columns="method", values="error")
    if not (
        len(d) == 8 * 8 * 3 * 5
        and len(time) == 32
        and len(by) == 8
        and np.isfinite(time).all().all()
    ):
        raise ValueError("Missing cut measurements")
    svg = page(
        "After a cut, speech history still shapes the mouth",
        "A previously published picture cannot be changed. Re-encoding only the last packet of audio reduces mouth-gap error after the boundary on seven of eight portraits.",
        "CHERTAVATAR   /   CANCELLATION   ·   192 MATCHED CUTS   ·   FOUR RECORDINGS",
        640,
    )
    svg += [
        text(
            40,
            122,
            "Error is the absolute difference in lip opening, expressed as a percentage of mouth width.",
            18,
            SUB,
        ),
        text(40, 176, "A. Mean error over time", 21, weight=700),
        text(659, 176, "B. First 400 ms of listening", 21, weight=700),
    ]

    def x(i):
        return 90 + 500 * (i + 16) / 32

    def y(v):
        return 477 - v * 1800

    svg += [
        '<rect x="90" y="230" width="250" height="247" fill="#f2f4f7"/>',
        text(215, 211, "Published speech packet", 15, SUB, "middle"),
        text(465, 211, "New listening packet", 15, SUB, "middle"),
    ]
    for v in [0, 0.04, 0.08, 0.12]:
        svg.extend(
            [line(90, y(v), 590, y(v)), text(78, y(v) + 5, f"{v:.0%}", 15, SUB, "end")]
        )
    svg.append(line(340, 228, 340, 477, SUB, 1.25))
    for i in [-16, -8, 0, 8, 16]:
        svg.append(text(x(i), 500, str(i * 40), 15, SUB, "middle"))
    svg.append(text(340, 528, "Time from first new packet (ms)", 16, SUB, "middle"))
    for kind, color in [("full", A), ("recode", B)]:
        points = " ".join(
            f"{x(i - 15.5):.2f},{y(v):.2f}" for i, v in enumerate(time[kind])
        )
        svg.append(
            f'<polyline points="{points}" stroke="{color}" stroke-width="3.2" stroke-linejoin="round" fill="none" />'
        )
    # The PCM-only control overlaps the unmodified trajectory.
    for i in range(16, 32, 2):
        xx = x(i - 15.5)
        yy = y(time.pcm.iloc[i])
        svg.append(
            f'<rect x="{xx - 3.5}" y="{yy - 3.5}" width="7" height="7" fill="white" stroke="{NOTE}" stroke-width="2"/>'
        )

    def z(v):
        return 738 + 300 * v / 0.16

    for v in [0, 0.04, 0.08, 0.12, 0.16]:
        svg += [
            line(z(v), 222, z(v), 477),
            text(z(v), 500, f"{v:.0%}", 15, SUB, "middle"),
        ]
    for i, (name, row) in enumerate(by.iterrows()):
        yy = 238 + i * 32
        svg.extend(
            [
                text(698, yy + 5, name[-2:], 16, SUB, "middle"),
                line(z(row.full), yy, z(row.recode), yy, "#9eb0c1", 3),
            ]
        )
        for kind, color, r in [("full", A, 6), ("recode", B, 4.7)]:
            svg.append(
                f'<circle cx="{z(row[kind])}" cy="{yy}" r="{r}" fill="{color}" stroke="white" stroke-width="1.4" />'
            )
    svg += [
        text(700, 211, "ID", 15, SUB, "middle"),
        text(888, 528, "Per-portrait mean error", 16, SUB, "middle"),
        line(40, 548, 1080, 548),
    ]
    for xx, name, color in [
        (40, "Original audio history", A),
        (339, "Replace waveform only", NOTE),
        (657, "Replace waveform and encoded history", B),
    ]:
        if color == NOTE:
            svg.append(
                f'<rect x="{xx}" y="567" width="10" height="10" stroke="{NOTE}" stroke-width="2" fill="white"/>'
            )
        else:
            svg.append(line(xx, 572, xx + 19, 572, color, 4))
        svg.append(text(xx + 29, 578, name, 17, color, weight=700))
    svg.append(
        text(
            40,
            614,
            "Reference frames use the audible portion only. Their mouth movements are model predictions, not human labels.",
            17,
            SUB,
        )
    )
    return end(svg)


def display_budget(folder):
    rows = pd.read_csv(folder / "external_spread.csv")
    all_rows = rows[(rows.comparison == "split") & (rows.order == "all")]
    table = all_rows.set_index(["method", "side"])
    if not table.index.is_unique or len(table) != 6 or not table.samples.eq(1648).all():
        raise ValueError("Incomplete spread of tested packets")
    title = "Can the renderer finish 16 frames within 640 ms?"
    parts = page(
        title,
        "Range, median and slowest observed packet times on 20 public development cases. The vertical line marks a single packet budget.",
        "CHERTAVATAR   /   STREAMEVAL DEVELOPMENT INPUTS   ·   FOUR STEPS   ·   512 × 384",
        606,
    )
    parts += [
        text(
            40,
            124,
            "1,648 matched blocks. The first and second packets each cover 640 ms of generated speech or silence.",
            18,
            SUB,
        ),
        text(40, 176, "Packet", 16, SUB, weight=700),
        text(222, 176, "Render time in ms", 16, SUB, weight=700),
    ]
    for x, caption in zip(
        [828, 907, 992, 1080], ["Median", "P95", "Max", "Late"], strict=True
    ):
        parts.append(text(x, 176, caption, 16, SUB, "end", 700))

    def loc(t):
        return 222 + t * 520 / 1200

    for tick in (0, 200, 400, 640, 800, 1000, 1200):
        color = NOTE if tick == 640 else "#dae2ea"
        parts += [
            line(loc(tick), 206, loc(tick), 469, color, 2 if tick == 640 else 1),
            text(
                loc(tick),
                494,
                str(tick),
                15,
                NOTE if tick == 640 else SUB,
                "middle",
                700 if tick == 640 else 400,
            ),
        ]
    parts += [
        text(loc(640), 199, "Deadline", 15, NOTE, "middle", 700),
        line(40, 337, 1080, 337),
    ]
    for j, (side, desc, method, label) in enumerate(
        [
            ("front", "First", "split", "eager"),
            ("front", "First", "fast", "optimized"),
            ("back", "Second", "split", "eager"),
            ("back", "Second", "fast", "optimized"),
        ]
    ):
        t = table.loc[(method, side)]
        y = 230 + j * 66 + (14 if j >= 2 else 0)
        color = B if method == "fast" else A
        median = t["median"]
        parts += [
            text(40, y + 6, f"{desc} · {label}", 16, color, weight=700),
            line(loc(t.fastest), y, loc(t.slowest), y, color, 2),
            line(loc(median), y, loc(t.p95), y, color, 9),
            f'<circle cx="{loc(median)}" cy="{y}" r="6" stroke="white" stroke-width="2" fill="{color}"/>',
        ]
        for q in [t.fastest, t.slowest]:
            parts.append(line(loc(q), y - 6, loc(q), y + 6, color, 2))
        for x, k in zip(
            [828, 907, 992, 1080], ["median", "p95", "slowest", "late"], strict=True
        ):
            parts.append(
                text(
                    x,
                    y + 6,
                    f"{t[k]:,.0f}",
                    17,
                    color if k == "late" else INK,
                    "end",
                    700,
                )
            )
    parts += [
        text(
            40,
            538,
            "Thin lines span all measured times. Thick lines run from the median to the 95th percentile.",
            17,
            SUB,
        ),
        text(
            40,
            571,
            "Includes GPU readback. Excludes cold start, cooling breaks, encoding, the network and playback on a phone.",
            17,
            SUB,
        ),
    ]
    return end(parts)


def displacement(folder):
    """Compare magnitudes within each instrument separately."""
    seeds = pd.read_csv(folder / "seed_effects.csv")
    long = pd.read_csv(folder / "long_ratios.csv")
    rows = []
    for lag in (8, 32, 64):
        for method, key in (("split4", "c"), ("adaptsplit", "d")):
            record = []
            for clock in ["display", "raw"]:
                selection = seeds[
                    (seeds.base == "full4")
                    & (seeds.test == method)
                    & (seeds.metric == "net" + str(lag))
                    & (seeds.track == clock)
                ]
                if (
                    len(selection) != 1
                    or selection.iloc[0].pairs != 32
                    or selection.iloc[0].portraits != 8
                ):
                    raise ValueError("Incomplete short trial")
                r = selection.iloc[0]
                record.append([r.estimate, r.low, r.high])
            span = long[(long.lag == lag) & (long.comparison == key + "_vs_w")]
            if len(span) != 1 or span.iloc[0].n != 8:
                raise ValueError("Incomplete long trial")
            row = span.iloc[0]
            record.append([row.ratio, row.low, row.high])
            rows.append(record)

    data = np.asarray(rows)
    if not (
        np.isfinite(data).all()
        and (data[:, :, 1] > 0).all()
        and (data[:, :, 0] >= data[:, :, 1]).all()
        and (data[:, :, 0] <= data[:, :, 2]).all()
    ):
        raise ValueError("Invalid intervals")
    top = max(1.2, np.ceil(data[:, :, 2].max() * 5) / 5)
    bottom = min(0.4, np.floor(data[:, :, 1].min() * 5) / 5)
    pieces = page(
        "How much shoulder movement survives packet splitting?",
        "Relative motion with four evaluations and two evaluations with an adapter, compared to intact four-step blocks. Separate short and long matched comparisons.",
        "CHERTAVATAR   /   EIGHT PAIRED PORTRAITS   /   512 × 384",
        678,
    )
    pieces.extend(
        [
            text(
                40,
                123,
                "Each dot is a paired ratio to the four-step whole block. Whiskers show 95% intervals across portraits.",
                18,
                SUB,
            ),
            text(
                40,
                155,
                "100% matches whole-block movement. Shading marks the 95–115% target.",
                17,
                SUB,
            ),
        ]
    )
    labels = [
        ("Display intervals", "31 s   ·   four seeds"),
        ("Source intervals", "31 s   ·   four seeds"),
        ("Visible endpoints", "30 min   ·   looped audio"),
    ]
    for col, (title, sub) in enumerate(labels):
        first = 202 + col * 302
        size = 198

        def x(t, first=first):
            return first + (t - bottom) / (top - bottom) * size

        pieces += [
            text(first, 203, title, 19, weight=700),
            text(first, 228, sub, 15, SUB),
            f'<rect x="{x(0.95)}" y="249" width="{x(1.15) - x(0.95)}" height="298" fill="#e6f2ea"/>',
        ]
        for j in np.arange(bottom, top + 0.01, 0.2 if top - bottom < 1.4 else 0.4):
            pieces.append(line(x(j), 249, x(j), 547))
            pieces.append(text(x(j), 569, f"{j:.0%}", 13, SUB, "middle"))
        pieces.append(line(x(1), 249, x(1), 547, INK, 1.2))
        for k, (v, lower, upper) in enumerate(data[:, col]):
            y = 276 + 105 * (k // 2) + 35 * (k % 2)
            color = B if not k % 2 else NOTE
            if col == 0:
                pieces.append(
                    text(
                        40,
                        y + 5,
                        "Four steps" if not k % 2 else "Two + adapter",
                        16,
                        color,
                        weight=700,
                    )
                )
                if not k % 2:
                    pieces.append(
                        text(
                            40,
                            y - 21,
                            ["8 intervals", "32 intervals", "64 intervals"][k // 2],
                            15,
                            SUB,
                        )
                    )
            pieces.extend(
                [
                    line(x(lower), y, x(upper), y, color, 3),
                    line(x(lower), y - 5, x(lower), y + 5, color, 1.4),
                    line(x(upper), y - 5, x(upper), y + 5, color, 1.4),
                    f'<circle cx="{x(v)}" cy="{y}" r="6" fill="{color}" stroke="white" stroke-width="1.2"/>',
                    text(first + 265, y + 5, f"{v:.1%}", 17, color, "end", 700),
                ]
            )
    pieces.extend(
        [
            line(40, 592, 1080, 592),
            text(
                40,
                621,
                "A display interval can span one or two 40 ms source ticks. Long runs compare visible, adequately lit endpoints.",
                16,
            ),
            text(
                40,
                648,
                "The tests differ in input and tracking. An increase in motion can also come from a jump or a change in framing.",
                16,
                SUB,
            ),
        ]
    )
    return end(pieces)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", nargs="?", type=Path, default=HERE)
    a = p.parse_args()
    if (a.root / "long_ratios.csv").exists():
        (a.root / "movement.svg").write_text(
            displacement(a.root), encoding="utf-8", newline="\n"
        )
    if (a.root / "external_spread.csv").exists():
        (a.root / "deadlines.svg").write_text(
            display_budget(a.root), encoding="utf-8", newline="\n"
        )
    if (a.root / "unheard_time.csv").exists():
        (a.root / "cuts.svg").write_text(cuts(a.root), encoding="utf-8", newline="\n")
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
