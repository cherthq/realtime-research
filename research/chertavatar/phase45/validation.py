"""Lock the additional long-session cohort and its matched light and motion metrics."""

import json
from pathlib import Path

import numpy as np

from .horizon import CYCLE, TICKS
from .longitudinal import ordinary
from .posture import LAGS
from .stability import blocks, deviations
from .tables import lines

# Order within each group follows VALIDATION.md
COHORT = (
    ("call07", 961220, "dev"),
    ("call02", 127135, "dev"),
    ("call01", 127135, "shared"),
    ("call03", 961221, "new"),
    ("call04", 127135, "shared"),
    ("call05", 961222, "new"),
    ("call06", 127135, "shared"),
    ("call08", 961223, "new"),
    ("call09", 127135, "shared"),
    ("call10", 961224, "new"),
)


def playback(ticks):
    """Frame 24 modulo 25 holds the last visible picture for a second tick."""
    x = np.asarray(ticks, float).reshape(-1)
    index = np.arange(len(x))
    dropped = (89 + index) % 25 == 24
    return x[index - dropped.astype(int)]


def counts(x, anchor):
    x = np.asarray(x, float).ravel()
    y = playback(x)
    captured = deviations(x, anchor)
    seen = deviations(y, anchor)
    return {
        **captured,
        "bright_ticks": int(sum(x > min(250, 1.5 * anchor))),
        "display_dark_ticks": seen["dark_ticks"],
        "display_black_ticks": seen["black_ticks"],
        "display_jumps": seen["jump_ticks"],
        "display_dark_max": seen["dark_max_ticks"],
    }


def light(root, job):
    seq = lines(Path(root) / job / "blocks.jsonl")
    return np.asarray([row["light"] for row in seq]).reshape(-1)


def matched(root, cases):
    for a, b in cases:
        schedule = json.loads((Path(root) / a / "protocol.json").read_text())
        cohort = (schedule["portrait"], schedule["seed"])
        label = {pair[:2]: pair[2] for pair in COHORT}.get(cohort, "discovery")
        pair = next(ordinary(root, [(a, b)]))
        anchor = np.median(light(root, a)[: CYCLE * TICKS])
        for tag in (a, b):
            timing = blocks(root, tag)
            yield {
                "group": label,
                "key": cohort[0],
                "seed": cohort[1],
                **pair,
                **timing,
                **counts(light(root, tag), anchor),
            }


def clean_motion(traces, root, pairs):
    """Keep only spans entirely clear of serious exposure failures on either path."""
    for left, right in pairs:
        a, b = traces[left], traces[right]
        if not a[["key", "power", "cycle"]].equals(b[["key", "power", "cycle"]]):
            raise ValueError("Different sources or timing")
        x, y = light(root, left), light(root, right)
        low = np.median(x[: CYCLE * TICKS]) * 0.5
        bad = np.r_[0, np.cumsum((x < low) | (y < low))]
        for lag in LAGS:
            table = a.xs(lag, level="lag")
            p, q = table.px, b.xs(lag, level="lag").px
            ok = bad[p.index] == bad[p.index + lag + 1]
            use = ok & p.notna() & q.notna()
            px, qx = p[use], q[use]
            yield {
                "base": left,
                "arm": right,
                "key": table.key.iloc[0],
                "lag": lag,
                "possible": len(p),
                "bright": int(ok.sum()),
                "paired": int(use.sum()),
                "lost_base": int(sum(ok & p.isna())),
                "lost_arm": int(sum(ok & q.isna())),
                "a": px.median(),
                "b": qx.median(),
                "ratio": qx.median() / max(px.median(), 1e-6),
                "a95": px.quantile(0.95),
                "b95": qx.quantile(0.95),
                "still_a": int((px < 0.1).sum()),
                "still_b": int((qx < 0.1).sum()),
            }
