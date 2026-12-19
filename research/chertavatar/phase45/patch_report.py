"""Contrast correct and displaced estimates of local green-area support."""

import argparse
from pathlib import Path

import pandas as pd

from . import tables
from .checks import require
from .patch_probe import STATS, count


def summarize(data):
    require(
        not data.duplicated(["name", "i"]).any()
        and set(data.name) == set(STATS)
        and set(data.i) == set(range(count(1800) - 1))
        and len(data) == len(STATS) * (count(1800) - 1)
        and data.n.isin([3 * 192, 4 * 192]).all()
        and data.groupby("i").events.nunique().eq(1).all()
        and data.groupby("name").threshold.nunique().eq(1).all()
        and data.positive.between(0, data.n).all()
        and data.events.between(0, data.n).all()
        and data.overlap.between(0, data[["positive", "events"]].min(axis=1)).all()
        and data["shift"].between(0, data[["positive", "events"]].min(axis=1)).all(),
        "Invalid contingency counts",
    )
    yield from aggregate(data)


def aggregate(data):
    for group, x in (
        ("early", data[data.i.between(25, 324)]),
        ("late", data[data.i >= 325]),
    ):
        for k, v in x.groupby("name"):
            hits, total, n, correct, shift = v[
                ["positive", "events", "n", "overlap", "shift"]
            ].sum()
            require(0 < total < n, "Insufficient contrast")
            fpr = (hits - correct) / (n - total)
            yield dict(
                period=group,
                score=k,
                n=n,
                events=total,
                fired=hits,
                overlap=correct,
                shifted=shift,
                recall=correct / total,
                displaced=shift / total,
                fpr=fpr,
                gain=(correct - shift) / total,
                eligible=(correct - shift) / total >= 0.20
                and correct / total > 0.4
                and fpr <= 0.01,
            )


def compact(data):
    n = count(1800) - 1
    cycles = (n + 24) // 25
    require(
        len(data) == cycles * len(STATS)
        and set(zip(data.name, data.cycle))
        == {(s, k) for s in STATS for k in range(cycles)}
        and data.groupby("cycle").events.nunique().eq(1).all()
        and data.groupby("name").threshold.nunique().eq(1).all()
        and data.positive.between(0, data.n).all()
        and data.events.between(0, data.n).all()
        and data.overlap.between(0, data[["positive", "events"]].min(axis=1)).all()
        and data["shift"].between(0, data[["positive", "events"]].min(axis=1)).all(),
        "Invalid cycle counts",
    )
    yield from aggregate(data.assign(i=data.cycle * 25))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("job")
    a = p.parse_args()
    x = pd.read_csv(a.root / a.job / "locations.csv")
    q = pd.DataFrame(summarize(x))
    # Group by block cycle for a compact report. Preserve the 25-block split.
    d = (
        x.assign(cycle=x.i // 25)
        .groupby(["name", "cycle"], as_index=False)
        .agg(
            threshold=("threshold", "first"),
            n=("n", "sum"),
            events=("events", "sum"),
            positive=("positive", "sum"),
            overlap=("overlap", "sum"),
            shift=("shift", "sum"),
        )
    )
    tables.save(a.out / "patch_cycles.csv", d)
    tables.save(a.out / "patch_local.csv", q)
    print(q.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
