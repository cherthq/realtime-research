"""Unpack the retained-state effect without interpreting individual seeds as people."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from .follow_tracks import PEOPLE, SEEDS, measure, rows, scales

AXES = ("anchor", "recent", "draw")
METRICS = (
    "g16_320",
    "g0_320",
    "g96_320",
    "late_idle",
    "open96",
    "reopen96",
    "low",
    "head96",
)


def partition(a):
    """Descriptive variance in a complete equally weighted finite factorial grid."""
    x = np.asarray(a, dtype=float)
    if x.shape != (4, 4, 4) or not np.isfinite(x).all():
        raise ValueError("Missing observations")
    residual = x - x.mean()
    terms = {}
    for order in [1, 2, 3]:
        for group in itertools.combinations(range(3), order):
            drop = tuple(i for i in range(3) if i not in group)
            part = residual.mean(axis=drop, keepdims=True)
            terms[group] = part - sum(
                term for key, term in terms.items() if set(key) < set(group)
            )
    if not np.allclose(sum(terms.values()), residual, atol=1e-9):
        raise ValueError("Unbalanced reconstruction")
    sums = {
        "_".join(AXES[i] for i in group): np.mean(term**2)
        for group, term in terms.items()
    }
    total = np.mean(residual**2)
    if not np.isclose(sum(sums.values()), total, atol=1e-12):
        raise ValueError("Partition drift")
    return dict(
        spread=x.std(),
        average=x.mean(),
        **{k: v / total if total else None for k, v in sums.items()},
    )


def check_inputs(folder):
    baseline = {
        (r["portrait"], r["past"], r["seed"]): r
        for r in rows(folder / "cross01" / "clips.jsonl")
    }
    factors = rows(folder / "factor01" / "clips.jsonl")
    if len(baseline) != 64 or len(factors) != 256:
        raise ValueError("Incomplete paired grid")
    for q in factors:
        k, s, h, z = q["portrait"], q["seed"], q["past"], q["anchor"]
        old = baseline[k, h, s]
        expect = old["start"].copy()
        expect[4] = baseline[k, z, s]["start"][4]
        if q["start"] != expect or q["future"]:
            raise ValueError("Contaminated state")
        if h == z and any(q[c] != old[c] for c in ("end", "sha")):
            raise ValueError("Failed exact diagonal check")
    for k in PEOPLE:
        fields = [q["start"] for q in factors if q["portrait"] == k]
        if [len(set(col)) for col in zip(*fields, strict=True)] != [
            1,
            1,
            4,
            1,
            4,
            1,
            4,
            1,
            1,
        ]:
            raise ValueError(
                "Expected variability only in the sink, recent video and PRNG"
            )
    return factors


def grid(archive, folder):
    frames = pd.read_csv(folder / "factorface01" / "tracks.csv")
    grouped = frames.groupby(["name", "flip"])
    refs = scales(archive)
    if len(grouped) != 512:
        raise ValueError("Unexpected track count")
    for q in check_inputs(folder):
        for flip in [0, 1]:
            camera = grouped.get_group((q["name"], flip))
            item, _ = measure(camera, q, refs[q["portrait"], flip], flip)
            yield dict(
                portrait=q["portrait"],
                anchor=q["anchor"],
                recent=q["past"],
                draw=q["seed"],
                mirror=flip,
                **{k: item[k] for k in METRICS},
            )


def analyze(t):
    for name in PEOPLE:
        for flip in [0, 1]:
            m = t[(t.portrait == name) & (t.mirror == flip)].set_index(list(AXES))
            if len(m) != 64 or not m.index.is_unique:
                raise ValueError("Missing cells")
            g = m.reindex(pd.MultiIndex.from_product([SEEDS] * 3, names=AXES))
            for v in METRICS:
                yield dict(
                    portrait=name,
                    mirror=flip,
                    metric=v,
                    **partition(g[v].to_numpy().reshape(4, 4, 4)),
                )


def main():
    p = argparse.ArgumentParser()
    for key in ["archive", "root", "out"]:
        p.add_argument(key, type=Path)
    a = p.parse_args()
    t = pd.DataFrame(grid(a.archive, a.root))
    out = pd.DataFrame(analyze(t))
    t.to_csv(a.out / "sources.csv", index=False, float_format="%.13g")
    out.to_csv(a.out / "source_effects.csv", index=False, float_format="%.9g")
    print(out.query("metric=='g96_320'").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
