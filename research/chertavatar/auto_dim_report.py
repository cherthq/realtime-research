"""Change in landmark timing under a known simulated dimming step."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from phase1 import movement, read, timing


def key(r):
    return tuple(r[k] for k in ("key", "panel", "portrait", "method", "shift", "seed"))


def run(folder):
    origins = {key(r): r for r in read(folder.parent / "a14check-sc/metrics.jsonl")}
    diffs = []
    for d in read(folder / "tracks.jsonl"):
        source = origins[key(d)]
        assert d["source_digest"] == source["digest"]
        t = np.arange(len(source["gaps"]))
        keep = t[(89 + source["offset"] + t) % 25 != 24]
        a = timing(source, keep)
        r = {**source, **d}
        b = timing(r, keep)
        delta = (movement(r) - movement(source)).abs()
        diffs.append(
            {
                "mode": d["mode"],
                "panel": d["panel"],
                "mae": d["mae"],
                "moved": int(a["signed"] != b["signed"]),
                "missing": b["missing"],
                "loss": int(b["excursion"] < 0.8 * a["excursion"]),
                "max": abs(b["signed"] - a["signed"]),
                "head": delta["head"].median() if delta["head"].count() else np.nan,
                "torso": delta["shoulder"].median()
                if delta["shoulder"].count()
                else np.nan,
            }
        )
    assert len(diffs) == 112
    agg = (
        pd.DataFrame(diffs)
        .groupby(["mode", "panel"])
        .agg(
            {
                "mae": "mean",
                "moved": "sum",
                "missing": "sum",
                "loss": "sum",
                "max": "max",
                "head": "median",
                "torso": "median",
            }
        )
    )
    print(agg.round(4).to_string())
    agg.to_csv(folder / "summary.csv")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
