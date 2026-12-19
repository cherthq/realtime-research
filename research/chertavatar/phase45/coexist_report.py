"""Recheck the two-owner test against the matching per-owner references."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import shared, tables
from .checks import require
from .coexist import plan, trials, REST, BURST


def order(pilot, count, bursts=False):
    slots = trials(pilot)
    require(count == len(slots) or (pilot and count == 1), "Incomplete trial set")
    for k, (offset, streams) in enumerate(slots[:count]):
        owner = {track: p for p, track in streams}
        for i, part, release, limit in plan(offset, 6 if pilot else shared.N, bursts):
            track = "quiet" if part == "whole" else "mixed"
            yield k, offset, i, part, owner[track], release, limit


def read(root, job):
    path = root / job
    cfg = json.loads((path / "protocol.json").read_text())
    info = json.loads((path / "complete.json").read_text())
    small = cfg["pilot"]
    bursts = cfg.get("rest_ms", 0) > 0
    require(
        (cfg.get("rest_ms", 0), cfg.get("burst_blocks", 0)) in [(0, 0), (REST, BURST)]
        and not (small and bursts),
        "Unexpected burst policy",
    )
    cells = trials(small)
    require(
        cfg["seed"] == shared.SEED
        and cfg["steps"] == 4
        and cfg["n"] == (6 if small else shared.N)
        and cfg["clock"] == shared.MS
        and cfg["trials"] == json.loads(json.dumps(cells))
        and len(set(cfg["pcm"].values())) == 2
        and info["delta"] == dict(SW=0, HW=0),
        "Bad interleaving controls",
    )
    refs = {"mixed": ("mixsplit", "fast"), "quiet": ("singlepath", "whole")}
    controls = {
        t: shared.reference(root / src, t, shared.N, cfg["pcm"][t], variant)
        for t, (src, variant) in refs.items()
    }
    guards = tables.lines(path / "guards.jsonl")
    packets = tables.lines(path / "blocks.jsonl")
    n = len(guards) // 2
    require(
        len(guards) == 2 * n
        and (n == len(cells) or (small and n == 1 and info["late"] > 0)),
        "Missing trial",
    )
    for g, (k, p, t) in zip(
        guards,
        ((j, p, t) for j, (_, items) in enumerate(cells[:n]) for p, t in items),
        strict=True,
    ):
        require(
            (g["trial"], g["portrait"], g["track"], g["initial"])
            == (k, p, t, controls[t][0][p]),
            "Wrong owner opening",
        )
    matched = 0
    for r in packets:
        if r["part"] != "front":
            t = "quiet" if r["part"] == "whole" else "mixed"
            require(
                (r.pop("sha"), r.pop("state")) == controls[t][1][r["portrait"], r["i"]],
                "Output or state differs from isolated run",
            )
            matched += 1
        r["test"] = "pilot" if small else ("bursts" if bursts else "panel")
    require(
        len(packets) == info["samples"] == n * cfg["n"] * 3
        and matched == info["exact"] == n * cfg["n"] * 2
        and sum(r["late"] for r in packets) == info["late"],
        "Missing output",
    )
    return packets, dict(
        test=packets[0]["test"],
        n=len(packets),
        exact=matched,
        late=info["late"],
        peak=info["peak"],
        reserved=info["reserved"],
        writes=info["events"].get("write", 0),
        consumed=info["events"].get("consumed", 0),
    )


def summary(rows):
    for test, group in rows.groupby("test"):
        cols = ["trial", "offset", "i", "part", "portrait", "release", "limit"]
        require(
            test in {"pilot", "panel", "bursts"}
            and list(group[cols].itertuples(index=False, name=None))
            == list(order(test == "pilot", group.trial.nunique(), test == "bursts")),
            "Incomplete or reordered release clocks",
        )
        cost = group.queue + group.service
        start = group.release + group.queue
        end = start + group.service
        active = group.trial.eq(group.trial.shift())
        require(
            group.queue.ge(0).all()
            and group.service.gt(0).all()
            and np.isfinite(end).all()
            and (start - end.shift())[active].ge(-0.003).all()
            and ((cost - group.limit) * (2 * group.late.astype(int) - 1))
            .ge(-0.003)
            .all(),
            "Impossible interleave",
        )
        if test == "pilot":
            require(
                (group.trial.nunique() == 1) == group[group.trial.eq(0)].late.any(),
                "Pilot stop condition not honored",
            )
        for (offset, part), q in group.groupby(["offset", "part"]):
            wall = q.queue + q.service
            yield dict(
                test=test,
                offset=offset,
                part=part,
                n=len(q),
                late=int(q.late.sum()),
                service=q.service.median(),
                queue=q.queue.median(),
                total=wall.median(),
                p95=wall.quantile(0.95),
                worst=wall.max(),
                slack=(q.limit - wall).min(),
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("jobs", nargs="+")
    a = p.parse_args()
    samples, proofs = zip(*(read(a.root, j) for j in a.jobs), strict=True)
    packets = pd.DataFrame([r for run in samples for r in run])
    costs = pd.DataFrame(summary(packets))
    for name, data in [("packets", packets), ("matches", proofs), ("costs", costs)]:
        tables.save(a.out / ("coexist_" + name + ".csv"), data)
    print(pd.DataFrame(proofs).to_string(index=False))
    print(costs.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
