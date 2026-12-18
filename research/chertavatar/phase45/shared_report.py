"""Read dual release traces and their independent trajectory controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import tables
from .checks import require
from .shared import CLIPS, MS, SEED, groups, plan, reference


def read(root, name, case):
    n, cells = groups(case)
    path = root / name
    cfg = json.loads((path / "protocol.json").read_text())
    info = json.loads((path / "complete.json").read_text())
    require(
        cfg["case"] == case
        and cfg["seed"] == SEED
        and cfg["steps"] == 4
        and cfg["n"] == n
        and len(cfg["references"]) == 2
        and len(set(cfg["pcm"].values())) == 2
        and info["samples"] == info["exact"] == n * len(cells) * 2
        and info["delta"] == dict(SW=0, HW=0),
        "Bad dual run",
    )
    expected = {
        c: reference(root / ref, c, n, cfg["pcm"][c])
        for c, ref in zip(CLIPS, cfg["references"], strict=True)
    }
    initial = tables.lines(path / "guards.jsonl")
    require(len(initial) == len(cells) * 2, "Missing openings")
    out = []
    for r in tables.lines(path / "blocks.jsonl"):
        p, c = r["portrait"], r["track"]
        g = initial[2 * r["trial"] + r["rank"]]
        require(
            (g["trial"], g["portrait"], g["track"], g["initial"])
            == (r["trial"], p, c, expected[c][0][p])
            and (r["sha"], r["state"]) == expected[c][1][p, r["i"]],
            "History or output differs from isolated execution",
        )
        out.append(
            dict(
                case=case,
                **{k: v for k, v in r.items() if k not in {"sha", "state", "method"}},
            )
        )
    require(
        len(out) == info["samples"] and sum(r["late"] for r in out) == info["late"],
        "Short file",
    )
    return out, dict(
        case=case,
        n=len(out),
        exact=info["exact"],
        late=info["late"],
        peak=info["peak"],
        reserved=info["reserved"],
        open_ms=np.median([r["ms"] for r in initial]),
    )


def summary(d):
    for case, rows in d.groupby("case"):
        n, cells = groups(case)
        schedule = [
            (j, shift, *x)
            for j, (shift, order) in enumerate(cells)
            for x in plan(shift, order, n)
        ]
        keys = ["trial", "shift", "i", "rank", "portrait", "track", "due"]
        require(
            schedule == list(rows[keys].itertuples(index=False, name=None)),
            "Reordered or incomplete clocks",
        )
        require(
            rows.queue.ge(0).all()
            and rows.ms.gt(0).all()
            and rows.service.ge(rows.ms - 0.003).all()
            and np.isfinite(rows[["queue", "service", "ms"]]).all().all(),
            "Invalid wall clock",
        )
        end = rows.due + rows.queue + rows.service
        start = rows.due + rows.queue
        same = rows.trial.eq(rows.trial.shift())
        require((start - end.shift())[same].ge(-0.003).all(), "Overlapping dispatches")
        require(
            ((rows.queue + rows.service - MS) * (2 * rows.late.astype(int) - 1))
            .ge(-0.003)
            .all(),
            "Mismatched miss count",
        )
        for (shift, rank), f in rows.groupby(["shift", "rank"]):
            cost = f.queue + f.service
            yield dict(
                case=case,
                shift=shift,
                rank=rank,
                count=len(f),
                late=int(f.late.sum()),
                service=f.service.median(),
                service95=f.service.quantile(0.95),
                queue=f.queue.median(),
                queue95=f.queue.quantile(0.95),
                total=cost.median(),
                total95=cost.quantile(0.95),
                maximum=cost.max(),
                slack=MS - cost.max(),
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("short")
    p.add_argument("--long")
    a = p.parse_args()
    rows, keys = [], []
    for job, case in [(a.short, "short"), (a.long, "long")]:
        if job:
            r, h = read(a.root, job, case)
            rows.extend(r)
            keys.append(h)
    d = pd.DataFrame(rows)
    service = pd.DataFrame(summary(d))
    for label, item in [("packets", d), ("matches", keys), ("costs", service)]:
        tables.save(a.out / ("shared_" + label + ".csv"), item)
    print(pd.DataFrame(keys).to_string(index=False))
    print(service.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
