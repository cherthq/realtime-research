"""Read the profiled symbols. Do not infer service latency from kernel totals."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .four_profile import classify
from .tables import save


def family(symbol):
    """Break down 'other' using the names observed in the first profile."""
    fixed = classify(symbol)
    if fixed != "other":
        return fixed
    if symbol.startswith("nvjet_tst_"):
        return "nvjet"
    if symbol.startswith("grouped("):
        return "grouped"
    if symbol.startswith("apply_rotation("):
        return "rotary"
    if symbol.startswith(("void normalize", "void denominator")):
        return "norm"
    return "other"


def collect(path):
    info = json.loads((path / "complete.json").read_text())
    cfg = json.loads((path / "protocol.json").read_text())
    if (info["verified"], info["passes"], len(info["counts"])) != (6, 4, 4):
        raise ValueError("Missing hash verification")
    for i in (2, 5):
        for j in (0, 1):
            k = json.loads((path / f"pass{i}_{j}.json").read_text())
            rows = k["kernels"]
            if (
                (k["block"], k["side"]) != (i, j)
                or sum(x["count"] for x in rows) != info["counts"][2 * (i == 5) + j]
                or any(classify(x["name"]) != x["group"] or x["ms"] < 0 for x in rows)
            ):
                raise ValueError("Kernel list changed")
            for x in rows:
                yield dict(
                    job=path.name,
                    control=cfg["source"],
                    width=cfg["width"],
                    block=i,
                    half=j,
                    group=family(x["name"]),
                    ms=x["ms"],
                    count=x["count"],
                )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("sources", nargs="+")
    a = p.parse_args()
    table = pd.DataFrame(row for job in a.sources for row in collect(a.root / job))
    keys = ["job", "control", "width", "block", "half", "group"]
    data = table.groupby(keys, as_index=False)[["ms", "count"]].sum()
    save(a.dest / "profile4.csv", data)
    print(
        data.pivot_table(
            index=["width", "half"],
            columns="group",
            values="ms",
            aggfunc="mean",
            fill_value=0,
        )
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    main()
