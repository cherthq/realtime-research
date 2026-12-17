"""Draw matched service and playout comparisons from the public numeric tables."""

import argparse
import math
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from phase3.records.common import cohort

ROOT = Path(__file__).resolve().parents[1] / "evidence/phase4"

INK = "#182d45"
A = "#396494"
B = "#007660"
GRID = "#d5dee8"
SUB = "#465e72"
NOTE = "#994326"


def paired(df, key, group, x, y, val, n):
    """Never divide sorted or unrelated trials. Match first, then summarize."""
    pivot = df[df[group].isin([x, y])].pivot(index=key, columns=group, values=val)
    if (
        len(pivot) != n
        or not np.isfinite(pivot[[x, y]]).all().all()
        or pivot[[x, y]].le(0).any().any()
    ):
        raise ValueError("Incomplete matched comparison")
    return pd.DataFrame(
        {
            "control": pivot[x],
            "trial": pivot[y],
            "ratio": pivot[x] / pivot[y],
            "gain": pivot[x] - pivot[y],
        }
    )


def measures(root):
    def table(key):
        return pd.read_csv(root / (key + ".csv"))

    b = table("blocks")
    state = table("pairs").query("method=='exact'")
    if len(state) != 32 or not state[["pixels", "state", "source"]].all().all():
        raise ValueError("Exact restart guard failed")
    static = table("requests")
    if not static[["pixels", "coded"]].all().all():
        raise ValueError("Changed visual bank")
    cohort(
        static,
        method=["direct", "compact", "hot"],
        key=["call02", "call07"],
        repeat=range(6),
        tick=sorted(static.tick.unique()),
    )
    if static.tick.nunique() != 6:
        raise ValueError("Incomplete prefix")
    static = (
        static.assign(cost=static.render_ms + static.encode_ms)
        .groupby(["method", "key", "repeat"], as_index=False)
        .cost.sum()
    )
    warm = table("lookup_turns")
    shift = table("chain_turns")
    for src in (warm, shift):
        if not src.exact.all():
            raise ValueError("Incomplete speech input")
    rows = [
        paired(
            b, ["key", "shift", "block"], "method", "checkpoint", "exact", "ms", 158
        ),
        paired(static, ["key", "repeat"], "method", "direct", "hot", "cost", 12),
        paired(warm, ["case", "phase"], "mode", "joint7", "sealed7", "first_video", 24),
        paired(warm, ["case", "phase"], "mode", "joint7", "sealed7", "delay", 24),
        paired(shift, ["case", "phase"], "mode", "joint7", "shiftD", "delay", 48),
    ]
    for frame in rows:
        if not np.isfinite(frame).all().all():
            raise ValueError("Empty measures")
    return rows


def text(x, y, body, size=17, fill=INK, anchor="start", weight=400):
    return (
        f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(body))}</text>'
    )


def line(x, y, x2, y2, color=GRID, w=1):
    return f'<path d="M{x:g} {y:g}L{x2:g} {y2:g}" stroke="{color}" stroke-width="{w}"/>'


def num(t):
    return f"{t:,.0f}" if t >= 100 else f"{t:.2f}"


def answer_window(root):
    turns = pd.read_csv(root / "chain_turns.csv")
    timed = turns.loc[turns["case"].isin(["answer", "math"])]
    values = {}
    for bound in ("low", "high"):
        t = paired(
            timed, ["case", "phase"], "mode", "joint7", "shiftD", "answer_" + bound, 32
        )
        for arm in ("control", "trial"):
            values[arm, bound] = t[arm]
    x = pd.DataFrame(values)
    if not (
        x.control.low.lt(x.control.high).all()
        and x.trial.low.lt(x.trial.high).all()
        and np.allclose(x.control.low - x.trial.low, x.control.high - x.trial.high)
    ):
        raise ValueError("Inconsistent answer boundaries")
    return x


def draw(root):
    rows = measures(root)
    words = answer_window(root)
    names = [
        ("Block rendering", "158 matched blocks · 512 × 384"),
        ("Reused listening video", "12 full silent prefixes · cache warm"),
        ("First listening packet", "24 turns · sealed cache, local receiver"),
        ("First sound with reuse", "Same 24 turns · from question end"),
        (
            "First sound with a timing change",
            "48 turns · earlier start with continuous video",
        ),
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1220" height="699" viewBox="0 0 1220 699" role="img" aria-labelledby="title desc">',
        '<title id="title">Rendering, listening packets and first sound</title>',
        '<desc id="desc">Durations in milliseconds on a logarithmic scale. A cached static opening saves work while the first spoken sound still depends on voice delivery and scheduling.</desc>',
        '<rect width="1220" height="699" fill="#ffffff"/>',
        '<g font-family="Arial, Helvetica, sans-serif" style="font-variant-numeric: tabular-nums">',
        text(32, 42, "Where the time goes", 29, weight=700),
        text(
            32,
            72,
            "One H100  ·  two solver steps  ·  median time in ms on a log scale  ·  speedups from matched pairs",
            18,
            SUB,
        ),
    ]
    for x, name, c in [(899, "Control", A), (1042, "Candidate", B)]:
        svg.extend(
            [
                f'<circle cx="{x}" cy="44" r="6" fill="{c}"/>',
                text(x + 16, 50, name, 18, c, weight=700),
            ]
        )

    def coord(value):
        if not 0.1 <= value <= 10000:
            raise ValueError("Point does not fit")
        return round(380 + math.log10(value) * 125, 3)

    for tick in (1, 10, 100, 1000, 10000):
        x = coord(tick)
        svg.extend(
            [line(x, 122, x, 548), text(x, 111, f"{tick:,}", 15, SUB, "middle", 600)]
        )
    svg.extend(
        [
            text(32, 111, "Measured interval", 15, SUB, weight=600),
            text(1015, 111, "Control", 15, A, "end", 600),
            text(1178, 111, "Candidate", 15, B, "end", 600),
            line(32, 122, 1180, 122),
        ]
    )
    for i, (d, (title, note)) in enumerate(zip(rows, names, strict=True)):
        med = d.median()
        a, b = coord(med.control), coord(med.trial)
        y = 158 + 71 * i
        svg.extend(
            [
                text(32, y - 2, title, 19, weight=700),
                text(32, y + 21, note, 15, SUB),
                line(a, y - 6, b, y + 6, SUB, 2),
                f'<circle cx="{a}" cy="{y - 6}" r="5.5" fill="{A}"/>',
                f'<circle cx="{b}" cy="{y + 6}" r="5.5" fill="{B}"/>',
                text(1015, y + 6, num(med.control), 20, A, "end", 600),
                text(1178, y + 6, num(med.trial), 20, B, "end", 600),
                line(32, y + 35, 1180, y + 35),
            ]
        )
    title = "First answer words"
    note = f"{len(words)} turns · two marked responses"
    svg.extend([text(32, 511, title, 19, weight=700), text(32, 534, note, 15, SUB)])
    for i, (arm, color, pos) in enumerate((("control", A, 1015), ("trial", B, 1178))):
        lo, hi = words[arm].median()
        y = 507 + 12 * i
        svg.extend(
            [
                line(coord(lo), y, coord(hi), y, color, 3),
                f'<circle cx="{coord((lo + hi) / 2)}" cy="{y}" r="5.5" fill="{color}"/>',
                text(pos, 519, f"{num(lo)}–{num(hi)}", 17, color, "end", 600),
            ]
        )
    svg.append(line(32, 548, 1180, 548))
    stat = rows[1].ratio.median()
    early = (rows[4].gain > 0.5).sum()
    later = (rows[4].gain < -0.5).sum()
    svg.extend(
        [
            text(
                32,
                582,
                f"Serving the silent opening was {stat:.0f}× faster with reuse. A separate test delivered its first packet {rows[2].ratio.median():.0f}× faster.",
                19,
                INK,
                weight=600,
            ),
            text(
                32,
                615,
                f"Changing the schedule helped {early} of {len(rows[4])} replies start earlier. {len(rows[4]) - early - later} tied. The first sound can be an acknowledgement.",
                17,
                SUB,
            ),
            text(
                32,
                645,
                f"Answer ranges show the medians of the lower and upper timing bounds. {int((words.control.low - words.trial.low > 0.5).sum())} of {len(words)} answers moved earlier.",
                17,
                SUB,
            ),
            text(
                32,
                675,
                "These warm tests exclude setup and phone playback. The new schedule still stalled after some interruptions.",
                17,
                NOTE,
            ),
            "</g></svg>",
        ]
    )
    return "\n".join(svg) + "\n"


def sizes(root):
    """Keep the paired clips and the two faces separate at both display sizes."""
    from . import grid

    table = pd.read_csv(root / "grid_images.csv")
    costs = pd.read_csv(root / "grid_cost.csv")
    grid.evaluate(table, costs)
    costs = costs.set_index("width")
    pairs = table.set_index(["key", "shift", "width"]).sort_index()
    colors = [A, B]
    xml = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="684" viewBox="0 0 1150 684" role="img" aria-labelledby="title desc">',
        '<title id="title">How rendering size affects appearance and motion</title>',
        '<desc id="desc">Changes against 512 by 384 on the same speech. Face, timing and display dimensions affect the comparison. Counts are repeated starts.</desc>',
        '<rect width="1150" height="684" fill="white"/><g font-family="Arial,Helvetica,sans-serif">',
        text(32, 45, "Would more pixels help both portraits?", 31, weight=700),
        text(
            32,
            79,
            "Each dot compares a bigger render with 512 × 384 at the same display size. Dark lines mark paired medians.",
            17,
            SUB,
        ),
        line(32, 102, 1118, 102),
    ]
    axes = [(263, 512), (582, 640)]

    def position(x, value):
        if value < -4 or value > 6:
            raise ValueError("Out of display range")
        return x + 22 * value

    for x, view in axes:
        xml.append(
            text(x + 20, 138, f"MUSIQ at {view} px", 18, anchor="middle", weight=600)
        )
        for tick in (-4, -2, 0, 2, 4, 6):
            z = position(x, tick)
            xml.extend(
                [
                    line(
                        z,
                        178,
                        z,
                        443,
                        SUB if tick == 0 else GRID,
                        1.2 if tick == 0 else 0.7,
                    ),
                    text(
                        z,
                        164,
                        ("+" if tick > 0 else "") + str(tick),
                        14,
                        SUB,
                        anchor="middle",
                    ),
                ]
            )
    for x, t in [(847, "Head"), (944, "Shoulder"), (1064, "Quiet openings")]:
        xml.append(text(x, 138, t, 16, anchor="middle", weight=700))
    xml.extend(
        [
            text(896, 163, "Relative movement", 14, SUB, "middle"),
            text(1064, 163, "512 → trial", 14, SUB, "middle"),
        ]
    )
    base = pairs.xs(512, level="width")
    for i, (who, person) in enumerate(
        [("call02", "Studio desk"), ("call07", "Brick room")]
    ):
        top = 205 + 140 * i
        ix = base.index.get_level_values("key").str.endswith(who)
        before = base.loc[ix]
        xml.append(text(32, top, person, 19, colors[i], weight=700))
        for j, w in enumerate((640, 768)):
            after = pairs.xs(w, level="width").loc[ix]
            if not before.index.equals(after.index) or len(before) != 16:
                raise ValueError("Missing portrait pair")
            y = top + 24 + 49 * j
            xml.append(text(32, y + 4, f"{w} × {w * 3 // 4}", 17))
            for x, view in axes:
                field = f"score{view}"
                deltas = after[field] - before[field]
                for n, value in enumerate(deltas):
                    xml.append(
                        f'<circle cx="{position(x, value):.2f}" cy="{y + (n % 4) * 5 - 8}" r="3.6" fill="{colors[i]}" fill-opacity=".7"/>'
                    )
                m = deltas.median()
                middle = position(x, m)
                xml.extend(
                    [
                        line(middle, y - 15, middle, y + 14, INK, 3),
                        text(x + 201, y + 5, f"{m:+.2f}", 16, INK, "end", 600),
                    ]
                )
            for cx, field in ((847, "head"), (944, "shoulder")):
                ratio = (after[field] / before[field]).median()
                xml.append(
                    text(
                        cx,
                        y + 5,
                        f"{ratio:.2f}×",
                        17,
                        NOTE if ratio < 0.9 or ratio > 1.15 else INK,
                        "middle",
                        600,
                    )
                )
            a, b = (int(z.false_open.sum()) for z in (before, after))
            xml.append(text(1064, y + 5, f"{a} → {b}", 17, anchor="middle"))
        xml.append(line(32, top + 100, 1118, top + 100))
    xml.extend(
        [
            text(32, 482, "First half of each 32-tick block", 18, weight=700),
            text(
                1118,
                482,
                "Median / p95 in ms    ·    late halves (both positions)",
                16,
                SUB,
                "end",
            ),
        ]
    )
    for i, w in enumerate((512, 640, 768)):
        y = 513 + i * 31
        row = costs.loc[w]
        x = 191 + row.front50
        high = 191 + row.front95
        xml.extend(
            [
                text(32, y + 5, f"{w} × {w * 3 // 4}", 17),
                line(191, y, x, y, A, 10),
                line(x, y, high, y, INK, 2),
                line(high, y - 8, high, y + 8, INK, 2),
                text(
                    951,
                    y + 5,
                    f"{row.front50:.0f} / {row.front95:.0f}",
                    17,
                    anchor="end",
                ),
                text(
                    1118,
                    y + 5,
                    f"{int(row.late)} / {int(2 * row.blocks)}",
                    17,
                    NOTE if row.late else INK,
                    "end",
                ),
            ]
        )
    count = int(before.quiet_n.sum())
    if not table.groupby(["width", table.key.str[-6:]]).quiet_n.sum().eq(count).all():
        raise ValueError("Different quiet time")
    xml.extend(
        [
            line(831, 499, 831, 588, NOTE, 1.6),
            text(831, 606, "640 ms", 14, NOTE, "middle", 600),
            text(
                32,
                635,
                "Higher MUSIQ means a higher technical score. Movement is the median of trial-to-base ratios. Less movement can hide errors.",
                16,
                SUB,
            ),
            text(
                32,
                662,
                f"Four recordings × four starts per portrait. Mouth counts use {count} quiet ticks per portrait at each size.",
                16,
                SUB,
            ),
            "</g></svg>",
        ]
    )
    return "\n".join(xml) + "\n"


def reuse(root):
    """Display full charged service in the actual randomized order."""
    from .lookup_report import repeat_costs

    plain, threaded, pooled, allocation, builds = (
        pd.read_csv(root / (n + ".csv"))
        for n in (
            "life",
            "life_registered",
            "life_slabs",
            "life_allocation",
            "life_build",
        )
    )
    summary = repeat_costs(plain, threaded, pooled, allocation, builds)
    results = summary[summary.uses.eq(256)].set_index(["job", "key"])
    methods = [
        ("lifetime", "Per tensor", A, plain),
        ("registered", "Parallel registration", NOTE, threaded),
        ("slabs", "Overlapped pool", B, pooled),
    ]
    top = 50 * math.ceil(max(150, summary.ratio.max() + 2) / 50)
    left, right, y0, y1 = 100, 628, 226, 506

    def sx(x):
        return left + (right - left) * x / 256

    def sy(y):
        return y1 - (y1 - y0) * y / top

    xml = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="660" viewBox="0 0 1160 660" role="img" aria-labelledby="title desc">',
        '<title id="title">Time saved preparing a repeated silent opening</title>',
        '<desc id="desc">For the same warmed renderer, divide total direct service time by the time to build one reusable bank plus the time spent reading it. Timing stops before speech.</desc>',
        '<rect width="1160" height="660" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
        text(
            34,
            37,
            "CHERTAVATAR     /     ONE H100     ·     FIXED LISTENING VIDEO",
            14,
            B,
            weight=700,
        ),
        text(34, 80, "How often does the same opening have to repeat?", 31, weight=700),
        text(
            34,
            115,
            "Speedup = time rendering every opening ÷ (one build + all lookups). The model and portrait are loaded in both arms.",
            17,
            SUB,
        ),
        line(34, 138, 1126, 138),
        text(34, 177, "First portrait in a fresh process", 20, weight=700),
        text(706, 177, "After 256 repeats", 20, weight=700),
        line(674, 160, 674, 558),
    ]
    for v in range(0, top + 1, 50):
        y = sy(v)
        xml += [
            text(
                left - 13,
                y + 5,
                f"{v}×",
                15,
                INK if v == 100 else SUB,
                "end",
                600 if v == 100 else 400,
            ),
            line(left, y, right, y, INK if v == 100 else GRID, 1.3 if v == 100 else 1),
        ]
    for count in (0, 64, 128, 192, 256):
        x = sx(count)
        xml += [line(x, y1, x, y1 + 6), text(x, y1 + 25, str(count), 15, SUB, "middle")]
    xml.append(
        text(
            (left + right) / 2,
            559,
            "Requests from the start of the run",
            16,
            SUB,
            "middle",
        )
    )
    for i, (job, label, color, d) in enumerate(methods):
        x = (35, 192, 437)[i]
        xml += [
            line(x, 201, x + 21, 201, color, 4),
            text(x + 29, 207, label, 15, color, weight=600),
        ]
        piece = d[d.key.eq("call07")].sort_values("repeat")
        t = piece.pivot(index="repeat", columns="method", values="wall").cumsum()
        curve = t.direct / (piece.setup.iloc[0] + t.sealed)
        if not np.isclose(curve.iat[-1], results.loc[(job, "call07"), "ratio"]):
            raise ValueError("Different opening order")
        points = " ".join(
            f"{sx(k + 1):.1f},{sy(value):.1f}" for k, value in enumerate(curve)
        )
        xml.append(
            f'<polyline points="{points}" stroke="{color}" fill="none" stroke-linejoin="round" stroke-width="2.6"/>'
        )
    for k, (key, role) in enumerate(
        [("call07", "First portrait"), ("call02", "Second portrait")]
    ):
        y = 222 + 182 * k
        xml += [
            text(706, y, role, 17, weight=600),
            text(998, y, "Setup", 15, SUB, "end"),
            text(1126, y, "Speedup", 15, SUB, "end"),
            line(706, y + 12, 1126, y + 12),
        ]
        for i, (job, label, color, _) in enumerate(methods):
            row = results.loc[(job, key)]
            a = y + 43 + 39 * i
            xml += [
                text(706, a, label, 16, color, weight=600),
                text(998, a, f"{row.build / 1000:.2f} s", 17, INK, "end"),
                text(1126, a, f"{row.ratio:.1f}×", 17, color, "end", 600),
            ]
    xml += [
        line(34, 580, 1126, 580),
        text(
            34,
            610,
            "Each bank holds synthetic silence only. Paired requests share a seed, prompt and codec. Every branch resumes with fresh speech.",
            16,
            SUB,
        ),
        text(
            34,
            638,
            "No playback, network or speech generation in these timings. In a separate 24-turn replay the first sound still took 3.26 s.",
            16,
            SUB,
        ),
        "</g></svg>",
    ]
    return "\n".join(xml) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, default=ROOT)
    folder = cli.parse_args().root
    from . import contrast_figure, diagnosis, outcomes

    (folder / "contrasts.svg").write_text(
        contrast_figure.draw(folder), encoding="utf8", newline="\n"
    )

    (folder / "comparison.svg").write_text(
        outcomes.draw(folder), encoding="utf8", newline="\n"
    )

    (folder / "transfer.svg").write_text(
        diagnosis.transfer(folder), encoding="utf8", newline="\n"
    )
    (folder / "reuse.svg").write_text(reuse(folder), encoding="utf8", newline="\n")
    (folder / "history.svg").write_text(
        diagnosis.history(folder), encoding="utf8", newline="\n"
    )
    (folder / "sizes.svg").write_text(sizes(folder), encoding="utf8", newline="\n")
    (folder / "timing.svg").write_text(draw(folder), encoding="utf8", newline="\n")
    (folder / "closure.svg").write_text(
        diagnosis.closure(folder), encoding="utf8", newline="\n"
    )
    (folder / "articulation.svg").write_text(
        diagnosis.draw(folder), encoding="utf8", newline="\n"
    )
