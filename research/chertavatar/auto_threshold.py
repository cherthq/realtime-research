"""Post hoc measurement sensitivity only. Retain the original 0.08 threshold."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import phase1
from auto_dim_report import key
from phase1 import read, timing


def capped(row):
    ticks = np.arange(len(row["gaps"]))
    return ticks[(89 + row["offset"] + ticks) % 25 != 24]


def run(root):
    base = {key(r): r for r in read(root / "a14check-sc/metrics.jsonl")}
    dim = read(root / "a14dim/tracks.jsonl")
    restart = [
        r
        for name in ("a14env", "a14cross")
        for r in read(root / (name + "-sc") / "metrics.jsonl")
        if r["method"] in ("joint", "bounded")
    ]
    assert len(restart) == 256 and len(dim) == 112
    data = []
    for level in (0.06, 0.08, 0.10, 0.12):
        with patch.object(phase1, "TH", level):
            for row in restart:
                x = timing(row, capped(row))
                data.append(
                    {
                        "threshold": level,
                        "method": row["method"],
                        "absolute": x["absolute"],
                        "edge": x["edge"],
                        "miss": x["miss"],
                        "false": x["false_open"],
                        "quiet": x["quiet_n"],
                    }
                )
            for changed in dim:
                row = base[key(changed)]
                a = timing(row, capped(row))
                b = timing({**row, **changed}, capped(row))
                data.append(
                    {
                        "threshold": level,
                        "method": changed["mode"],
                        "delta": abs(a["signed"] - b["signed"]),
                        "moved": int(a["signed"] != b["signed"]),
                        "loss": int(b["excursion"] < 0.8 * a["excursion"]),
                    }
                )
    frame = pd.DataFrame(data)
    groups = frame.groupby(["threshold", "method"])
    g = groups.agg(
        {
            "absolute": "median",
            "edge": "sum",
            "miss": "sum",
            "false": "sum",
            "quiet": "sum",
            "delta": "max",
            "moved": "sum",
            "loss": "sum",
        }
    )
    g["p95"] = groups.absolute.quantile(0.95)
    g.to_csv(root / "threshold.csv")
    print(g.round(2).to_string())


if __name__ == "__main__":
    run(Path(sys.argv[1]))
