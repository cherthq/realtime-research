"""Aggregate completed single-pass runs. Keep every failed screen visible."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase1 import KEY, read, reduce, summary


def compare(rows):
    data = reduce(rows)
    stats = summary(data)
    records = []
    for (panel, method), g in data.groupby(["panel", "method"]):
        group = [r for r in rows if r["panel"] == panel and r["method"] == method]
        times = np.concatenate([r["ms"] for r in group])
        assert (times > 0).all()
        diffs = []
        for arm in ("joint", "bounded"):
            other = data[(data.panel == panel) & (data.method == arm)]
            diff = g.set_index(KEY).absolute_24 - other.set_index(KEY).absolute_24
            assert len(diff) == len(g) and diff.notna().all()
            diffs.extend(
                [int((diff < 0).sum()), int((diff == 0).sum()), int((diff > 0).sum())]
            )
        records.append(
            [
                panel,
                method,
                len(times),
                np.median(times),
                np.quantile(times, 0.95),
                int((times >= 1280).sum()),
                g.absolute_24.quantile(0.95),
                *diffs,
            ]
        )
    comp = pd.DataFrame(
        records,
        columns=[
            "panel",
            "method",
            "blocks",
            "ms50",
            "ms95",
            "over",
            "cap95",
            "w_j",
            "t_j",
            "l_j",
            "w_b",
            "t_b",
            "l_b",
        ],
    )
    agg = stats.merge(comp, on=["panel", "method"], validate="1:1")
    reasons = []
    for row in agg.itertuples():
        part = agg[agg.panel == row.panel].set_index("method")
        j = part.loc["joint"]
        q = part.loc["bounded"]
        flags = []
        if max(row.mae50, row.capped50) > 100:
            flags.append("median")
        if row.mae95 > j.mae95 or row.cap95 > j.cap95:
            flags.append("tail")
        if row.miss or row.loss or row.loss24:
            flags.append("word")
        if row.jumps:
            flags.append("motion")
        if row.false > q.false:
            flags.append("quiet")
        if row.ms95 > j.ms95 * 1.05 or row.over:
            flags.append("cost")
        reasons.append(",".join(flags) or "check generalization")
    agg["flags"] = reasons
    return agg, data


def run(root, job):
    folder = root / job
    scorer = root / (job + "-sc")
    entries = read(scorer / "metrics.jsonl")
    meta = json.loads((folder / "complete.json").read_text())
    assert (
        meta["clips"]
        == json.loads((scorer / "complete.json").read_text())["clips"]
        == len(entries)
    )
    plan = json.loads((folder / "protocol.json").read_text())
    arms = plan["arms"]
    assert len(arms) == len(set(arms))
    assert all(r["passes"] == 1 for r in read(folder / "blocks.jsonl"))
    agg, data = compare(entries)
    for _, g in data.groupby(KEY):
        assert set(g.method) == set(arms)
    agg.to_csv(folder / "summary.csv", index=False)
    data.to_csv(folder / "pairs.csv", index=False)
    print(
        agg[
            [
                "panel",
                "method",
                "n",
                "mae50",
                "mae95",
                "capped50",
                "cap95",
                "false",
                "loss24",
                "jumps",
                "ms95",
                "w_b",
                "t_b",
                "l_b",
                "flags",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )
    if meta["pulses"]:
        pulse = pd.read_csv(folder / "regions.csv")
        assert len(pulse) == meta["pulses"] * 5 * 32 * (len(arms) - 1)
        a = pulse.groupby(["arm", "pair", "block"]).outside.mean().unstack()
        base = a.loc["bounded"]
        print(a.groupby("arm").median().round(3).to_string())
        a["wins4"] = (a[4] < a.index.get_level_values(1).map(base[4])).astype(int)
        a.to_csv(folder / "propagation.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("jobs", nargs="+")
    a = p.parse_args()
    for job in a.jobs:
        run(a.root, job)
