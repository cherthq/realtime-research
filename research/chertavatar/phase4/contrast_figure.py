"""Track each change across paired audio and portrait resamples."""

from pathlib import Path

import numpy as np
import pandas as pd

from .figure import GRID, INK, NOTE, SUB, A, B, line, text
from .resampling import PAIRS, check

TITLE = "Which changes hold across recordings?"
COLUMNS = (
    ("render_ms", "Render time", "ms per block"),
    ("quiet_ms", "Open in pauses", "ms per clip"),
    ("active_pp", "Speech misses", "percentage points"),
    ("head", "Head motion", "relative change"),
    ("torso", "Shoulder motion", "relative change"),
)
ROWS = (
    ("Use two steps", "Four → two, with adapter"),
    ("Split the block", "Two → split at 16 ticks"),
    ("Add the cue", "Split → split with cue"),
    ("All three changes", "Four → split with cue"),
)


def pretty(metric, v):
    if metric == "active_pp":
        p = f"{v:+.1f}"
    elif metric in ("head", "torso"):
        p = f"{v:+.1f}%"
    else:
        p = f"{v:+.0f}"
    if float(p.rstrip("%")) == 0:
        return "0"
    return p.replace("-", "−")


def chart(z):
    xml = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="730" viewBox="0 0 1200 730" role="img" aria-labelledby="title desc">',
        f'<title id="title">{TITLE}</title>',
        '<desc id="desc">Changes in renderer work, sustained mouth opening, missed articulation and displacement. Horizontal ranges resample whole recordings and portraits, keeping both alignments.</desc>',
        '<rect width="1200" height="730" fill="#fff"/>',
        '<g font-family="Inter, Arial, sans-serif">',
        text(34, 36, "CHERTAVATAR    /    SHORT REPLAYS", 14, A, weight=700),
        text(34, 80, TITLE, 30, weight=700),
        text(
            34,
            111,
            "4 recordings  ×  8 transfer portraits  ×  2 starting positions     ·     512 × 384     ·     One H100",
            18,
            SUB,
        ),
        line(34, 134, 1166, 134),
        text(34, 172, "Change", 18, weight=600),
        text(34, 196, "Compared on the same inputs", 15, SUB),
        '<rect x="24" y="491" width="1152" height="93" rx="6" fill="#f1f6f9"/>',
    ]
    for i, (label, subtitle) in enumerate(ROWS):
        top = 218 + i * 91
        xml += [
            text(34, top + 35, label, 19, weight=650),
            text(34, top + 60, subtitle, 15, SUB),
        ]
        if i < 2:
            xml.append(line(34, top + 90, 1166, top + 90))
    for position, (metric, title, unit) in enumerate(COLUMNS):
        center = 363 + position * 178
        values = z.xs(metric, level="outcome")
        motion = metric in ("head", "torso")
        if motion:
            values = (values - 1) * 100
        mag = max(float(np.max(abs(values.to_numpy()))), 1.0)
        amount = 10 ** np.floor(np.log10(mag))
        limit = round(np.ceil(mag / (amount / 2)) * amount / 2, 2)
        cap = pretty(metric, limit).lstrip("+")
        xml += [
            text(center, 172, title, 17, INK, "middle", 600),
            text(center, 196, unit, 15, SUB, "middle"),
            text(center - 76, 607, "−" + cap, 13, SUB),
            text(center + 76, 607, "+" + cap, 13, SUB, "end"),
            text(center, 607, "0", 13, SUB, "middle"),
        ]
        for j, key in enumerate(PAIRS):
            baseline = 218 + 91 * j
            y = baseline + 53
            r = values.loc[key]
            mid, lo, hi = center + 76 * np.array([r.estimate, r.low, r.high]) / limit
            color = A if motion else B if r.estimate < 0 else NOTE
            xml += [
                line(center - 76, y, center + 76, y, GRID),
                line(center, y - 11, center, y + 11, SUB),
                line(lo, y, hi, y, color, 3),
                line(lo, y - 5, lo, y + 5, color, 2),
                line(hi, y - 5, hi, y + 5, color, 2),
                f'<circle cx="{mid:.2f}" cy="{y}" r="5.5" fill="{color}" stroke="#fff" stroke-width="1"/>',
                text(
                    center, y - 19, pretty(metric, r.estimate), 17, INK, "middle", 600
                ),
            ]
    xml += [
        line(34, 625, 1166, 625),
        text(
            34,
            653,
            "Dots show the paired estimate. Bars span the middle 95% of 10,000 resamples of recordings and portraits.",
            16,
            SUB,
        ),
        text(
            34,
            680,
            "Lower is better in the first three columns. Motion shows median displacement change. A larger movement need not look more natural.",
            16,
            SUB,
        ),
        text(
            34,
            707,
            "Only four recording sources. These ranges describe sensitivity to the sample. Render time excludes the caller’s wait for audio.",
            16,
            SUB,
        ),
        "</g></svg>",
    ]
    return "\n".join(xml) + "\n"


def draw(folder):
    def table(name):
        return pd.read_csv(Path(folder) / (name + ".csv"))

    return chart(check(table))
