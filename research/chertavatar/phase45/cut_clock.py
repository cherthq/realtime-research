"""Paired interruption timings, conditional on reproducing the same trajectory."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import intervals, repair_results, tables
from .design import TRANSFER

SCHEDULES = ("single_preflight", "three_serial")
KEY = ["id", "cut", "future", "mode"]
COST = ["repair", "packet", "total"]
SIGNS = [
    "previous",
    "video",
    "pcm",
    "audio",
    "cue",
    "kv",
    "after",
    "follow",
    "new",
    "sha",
    "file",
    "side",
]


def single(root, job, kind):
    src = root / job
    cfg = json.loads((src / "protocol.json").read_text())
    meta = json.loads((src / "complete.json").read_text())
    if cfg["resident"] != (kind == SCHEDULES[0]) or cfg["cool"] != 0.23:
        raise ValueError("Configuration not registered")
    repair_results.load(src, "back", False)
    df = pd.DataFrame(tables.lines(src / "branches.jsonl"))
    return df, meta["peak"] / 2**30


def matched(a, b):
    if (
        len(a) != 1152
        or len(b) != len(a)
        or a.duplicated(KEY).any()
        or not a[KEY].equals(b[KEY])
    ):
        raise ValueError("Wrong cuts or order")
    if not a[SIGNS].equals(b[SIGNS]):
        raise ValueError("Altered committed state, continuation, or target")
    times = a[KEY].copy()
    times["portrait"] = times.id.str.split("-").str[0]
    for code, table in zip(("one", "three"), (a, b), strict=True):
        if not np.isfinite(table[COST].values).all() or not np.allclose(
            table.packet + table.repair, table.total, atol=0.002, rtol=0
        ):
            raise ValueError("Invalid measured cost")
        for col in COST:
            times[code + "_" + col] = table[col]
    return times


def summarize(d):
    if (
        len(d) != 1152
        or d.duplicated(KEY).any()
        or set(d.portrait) != set(TRANSFER)
        or not d.groupby(["portrait", "future", "mode"]).size().eq(12).all()
        or set(d["mode"]) != set(repair_results.TRIALS["back"])
        or set(d.future) != {"idle", "next"}
    ):
        raise ValueError("Incomplete timing pairs")
    delta = d.three_total - d.one_total
    for (future, mode), q in d.groupby(["future", "mode"]):
        row = {"future": future, "mode": mode, "n": len(q)}
        for code in ("one", "three"):
            t = q[code + "_total"]
            row.update(
                {
                    code + "_edit": q[code + "_repair"].median(),
                    code + "_packet": q[code + "_packet"].median(),
                    code + "_p50": t.median(),
                    code + "_p95": t.quantile(0.95),
                    code + "_max": t.max(),
                    code + "_miss": int(sum(t > 640)),
                }
            )
        diff = delta.loc[q.index].groupby(q.portrait).median().to_numpy()
        change, low, high = (float(v[0]) for v in intervals.bootstrap(diff[:, None]))
        yield dict(**row, delta=change, low=low, high=high)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("jobs", nargs=2)
    a = p.parse_args()
    (x, left), (y, right) = [
        single(a.root, j, k) for j, k in zip(a.jobs, SCHEDULES, strict=True)
    ]
    table = matched(x, y)
    score = pd.DataFrame(summarize(table))
    info = [
        dict(job=j, setting=k, peak_gib=v, matched=len(table))
        for j, k, v in zip(a.jobs, SCHEDULES, [left, right], strict=True)
    ]
    tables.save(a.out / "cut_arms.csv", info)
    tables.save(a.out / "cut_pairs.csv", table)
    tables.save(a.out / "cut_costs.csv", score)
    print(info)
    print(score[score["mode"].isin(["recode", "full"])].round(3).to_string(index=False))
    print(score[["one_miss", "three_miss"]].sum())


if __name__ == "__main__":
    main()
