"""A paired view of streaming speed and retained motion over long trajectories."""

import numpy as np
import pandas as pd

from . import lineage_report as report
from .figure import GRID, INK, NOTE, SUB, A, B, line, text

MODES = [
    ("lineage4", "adaptive", "Four steps", SUB),
    ("lineage2", "adaptive", "Two steps", A),
    ("rollgate", "fixed", "Two steps, split", B),
    ("rollgate", "hold28", "Split + mouth cue", B),
]


def profiles(load):
    times, checks, _ = report.compare(load)
    reference = checks.loc[checks.panel == "all"].set_index(["job", "method"])
    transfer = checks.loc[checks.panel == "transfer"].set_index(["job", "method"])
    baseline = None
    result = []
    for job, method, label, color in MODES:
        d = load(report.TITLES[job] + "_motion")
        movement = (
            d.loc[(d.method == method) & d.transfer].set_index("key").body.sort_index()
        )
        if baseline is None:
            baseline = movement
        points = movement / baseline
        c = reference.loc[job, method]
        score = transfer.loc[job, method]
        if not (
            len(points) == 8
            and (points > 0).all()
            and np.isfinite(points).all()
            and np.isclose(points.median(), score.body)
            and np.isclose(times.loc[(job, method), "p50"], c.p50)
            and c.late == 0
        ):
            raise ValueError("Inconsistent portrait comparisons or late returns")
        result.append(
            {
                "job": job,
                "method": method,
                "name": label,
                "color": color,
                "points": points.to_numpy(),
                "p50": c.p50,
                "p95": c.p95,
                "sound": c.abs_lag,
                "still": c.duration / 1000,
                "median": score.body,
                "passed": bool(c.passed and score.passed),
            }
        )
    return result


def draw(folder):
    rows = profiles(lambda label: pd.read_csv(folder / (label + ".csv")))
    a, c = rows[0], rows[2]
    change = 100 * (1 - c["p50"] / a["p50"])
    coverage = sum(c["points"] < 0.9)
    if not (c["median"] < 0.90 and change > 0 and not any(r["passed"] for r in rows)):
        raise ValueError("Update the chart conclusion for the new result")

    def xx(v):
        if not 0.25 <= v <= 1.5:
            raise ValueError("Extend the shoulder axis")
        return 682 + (v - 0.25) * 276

    xml = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="650" viewBox="0 0 1120 650" role="img" aria-labelledby="title desc">',
        '<title id="title">The split renderer is faster but loses shoulder movement</title>',
        '<desc id="desc">Paired H100 render times across ten portraits and motion ratios for the eight transfer portraits. The median shoulder movement falls below the 90 percent target.</desc>',
        '<rect width="1120" height="650" fill="#fff"/>',
        '<g font-family="Inter, Arial, sans-serif">',
        text(34, 38, "CHERTAVATAR    /    MATCHED RENDER TEST", 14, A, weight=700),
        text(
            34,
            83,
            f"Render time falls {change:.0f}% and shoulder movement falls {100 * (1 - c['median']):.0f}%",
            28,
            weight=700,
        ),
        text(
            34,
            115,
            "One H100   ·   512 × 384   ·   Same 30.72 seconds of audio per portrait   ·   24 FPS display cap",
            17,
            SUB,
        ),
        line(34, 142, 1086, 142),
        text(34, 177, "A   Time to render 32 frames", 21, weight=700),
        text(34, 204, "10 portraits × 24 blocks. Bar shows the median.", 16, SUB),
        text(34, 232, "Renderer", 14, SUB, weight=700),
        text(485, 232, "Median", 14, SUB, "end", 700),
        text(570, 232, "p95", 14, SUB, "end", 700),
        line(612, 162, 612, 472),
        text(644, 177, "B   Shoulder movement retained", 21, weight=700),
        text(
            644, 204, "Eight transfer portraits, each paired with four steps.", 16, SUB
        ),
        f'<rect x="{xx(0.90)}" y="248" width="{xx(1.15) - xx(0.90)}" height="213" fill="#e5f4ee"/>',
        text(1084, 232, "Median", 14, SUB, "end", 700),
    ]
    for v in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
        x = xx(v)
        xml.extend(
            (
                line(x, 248, x, 461, SUB if v == 1 else GRID),
                text(x, 484, f"{100 * v:.0f}%", 13, SUB, "middle"),
            )
        )
    for i, r in enumerate(rows):
        y = 276 + 52 * i
        color = r["color"]
        if r["p50"] > 1000:
            raise ValueError("Render times out of range")
        xml.extend(
            [
                text(34, y + 5, r["name"], 17, INK, weight=600 if i == 2 else 400),
                f'<rect x="208" y="{y - 8}" width="192" height="16" rx="3" fill="#edf2f6"/>',
                f'<rect x="208" y="{y - 8}" width="{0.192 * r["p50"]:.1f}" height="16" rx="3" fill="{color}"/>',
                text(485, y + 5, f"{r['p50']:.0f} ms", 16, color, "end", 700),
                text(570, y + 5, f"{r['p95']:.0f} ms", 16, INK, "end"),
                text(
                    1084,
                    y + 5,
                    f"{100 * r['median']:.0f}%",
                    17,
                    NOTE if r["median"] < 0.9 else INK,
                    "end",
                    700,
                ),
            ]
        )
        if i == 0:
            xml.append(text(xx(1.0) - 15, y + 5, "Four-step reference", 14, SUB, "end"))
            xml.append(f'<circle cx="{xx(1.0)}" cy="{y}" r="5" fill="{color}"/>')
        else:
            for j, v in enumerate(sorted(r["points"])):
                offset = (0, -8, 8, -4, 4, -9, 9, 0)[j]
                xml.append(
                    f'<circle cx="{xx(v):.1f}" cy="{y + offset}" r="4.6" fill="{color}" stroke="#fff" stroke-width="1"/>'
                )
    xml.extend(
        [
            text(
                34,
                484,
                "The timer starts once the required audio has arrived.",
                15,
                SUB,
            ),
            line(34, 510, 1086, 510),
            text(
                34,
                547,
                f"{coverage} of 8 portraits fall below the 90% motion floor with split rendering.",
                20,
                NOTE,
                weight=700,
            ),
            text(
                34,
                579,
                "The shaded band marks the 90–115% target. Each dot represents a portrait. More motion can also reflect drift.",
                16,
                INK,
            ),
            text(
                34,
                610,
                "The two-step paths use a trained adapter. Render times exclude model loading, voice generation and playback.",
                16,
                SUB,
            ),
            "</g></svg>",
        ]
    )
    return "\n".join(xml) + "\n"
