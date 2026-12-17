"""Select a subset from recording 1. Expose the other three only to evaluation."""

import json
from pathlib import Path

import numpy as np

LAYERS = 48
METRICS = ("fixed", "one", "two", "unchanged", "ref", "recent", "active")
ROUTES = ("mlp", "text")
INPUTS = json.loads(
    (Path(__file__).resolve().parents[1] / "replay/cases.json").read_text()
)
STUDY = tuple(x["key"] for x in INPUTS)
DESIGN = tuple(k for k in STUDY if k.startswith("case-1-"))


def read(root):
    folder = root / "react"
    done = json.loads((folder / "complete.json").read_text())
    if done.get("thermal_us") != {"HW": 0, "SW": 0}:
        raise ValueError("Missing clean thermal window")
    entries = [
        json.loads(x) for x in (folder / "distances.jsonl").read_text().splitlines()
    ]
    if done["rows"] != len(entries):
        raise ValueError("Missing feature responses")
    return entries


def profile(entries, inputs):
    """Assemble one design or evaluation set. Require a quiet repeated control."""
    values = np.full((len(inputs), 6, 2, LAYERS, len(METRICS)), np.nan)
    active = np.full(values.shape[:2], -1)
    for r in entries:
        if r["key"] not in inputs:
            continue
        i, j = inputs.index(r["key"]), r["block"]
        a, b = ROUTES.index(r["method"]), r["layer"]
        if (
            j not in range(6)
            or b not in range(LAYERS)
            or np.isfinite(values[i, j, a, b]).any()
        ):
            raise ValueError("Repeated or unknown activation")
        sound = ("silent", "sound").index(r["mode"])
        if active[i, j] not in (-1, sound):
            raise ValueError("Inconsistent audio label")
        active[i, j] = sound
        values[i, j, a, b] = [r[field] for field in METRICS]
    if not (
        np.isfinite(values).all()
        and values.min() >= 0
        and (values[..., 3] <= 1).all()
        and (values[:, 0, ..., 3] == 1).all()
        and not values[:, 0, ..., [0, 1, 2, 4, 5, 6]].any()
        and (active[:, 0] == 0).all()
        and (active.max(axis=1) == 1).all()
    ):
        raise ValueError("Invalid response or different baseline")
    return values[:, 1:], active[:, 1:]


def select(entries, *, count=0, limit=0.05):
    """Qualify each path independently on the two design cases. Preserve LoRA sites."""
    if count not in (0, 1, 2) or not 0 < limit <= 1:
        raise ValueError("Invalid qualification rule")
    table, _ = profile(entries, DESIGN)
    worst = table[..., count].max(axis=(0, 1))
    return tuple(
        (i, path)
        for i in range(LAYERS)
        for j, path in enumerate(ROUTES)
        if i not in (0, 24, 47) and worst[j, i] <= limit
    )


def verify(frame):
    import pandas as pd

    from phase3.records.common import cohort

    cohort(frame, key=STUDY, block=range(6), method=ROUTES, layer=range(LAYERS))
    design = frame[frame.key.isin(DESIGN)]
    holdout = frame[~frame.key.isin(DESIGN)]
    profile(design.to_dict("records"), DESIGN)
    profile(holdout.to_dict("records"), tuple(k for k in STUDY if k not in DESIGN))
    summary = []
    for i, label in enumerate(METRICS[:3]):
        chosen = set(select(design.to_dict("records"), count=i))
        score = holdout[holdout.block > 0]
        for path in ROUTES:
            sub = score[score.method == path]
            take = sub[sub.layer.isin([b for b, p in chosen if p == path])]
            summary.append(
                {
                    "method": path,
                    "panel": label,
                    "p50": sub[label].median(),
                    "p95": sub[label].quantile(0.95),
                    "active": sub.active.median(),
                    "recent": sub.recent.median(),
                    "full_ref": sub.ref.median(),
                    "exact": sub.unchanged.mean(),
                    "selected": take.layer.nunique(),
                    "within": take[label].le(0.05).sum(),
                    "total": len(take),
                    "max": take[label].max() if len(take) else None,
                }
            )
    return pd.DataFrame(summary)


def export(root):
    import pandas as pd

    return {"responses": pd.DataFrame(read(root))}
