"""Describe persistent relative eye closures and mouth opening on a fixed clock."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .face_report import spans
from .horizon import count, sample
from .tables import save
from .validation import COHORT, light

BLOCKS = count(1800)
TICK = np.concatenate([sample(i, BLOCKS) + 32 * i for i in range(BLOCKS)])
DENSE = np.bincount(TICK // 32)[TICK // 32] == 32
UNIFORM = (TICK % 8 == 2) & (TICK < 800 * 56)
CORE = (TICK % 800 >= 264) & (TICK % 800 < 376)


def measured(root, job, key, flip, second):
    folder = second if flip else "drift" + job[4:]
    x = pd.read_csv(root / folder / (job + ".csv"))
    if (
        set(x.job) != {job}
        or set(x.key) != {key}
        or not np.array_equal(TICK, x.i * 32 + x.j)
        or not x.ok.isin([0, 1]).all()
    ):
        raise ValueError("Different session or timeline")
    y = x[["left", "right", "gape"]].to_numpy(float)
    if not np.array_equal(np.isfinite(y).all(axis=1), x.ok):
        raise ValueError("Inconsistent landmarks")
    return y


def duration(clock, values):
    """Never join disjoint full-rate excerpts or infer blinks from single frames."""
    if len(clock) != len(values) or not np.all(np.diff(clock) > 0):
        raise ValueError("Wrong clock")
    total = partial = longest = 0
    for segment in np.split(values, np.where(np.diff(clock) > 1)[0] + 1):
        for a, b in spans(segment < 0.65):
            if b - a >= 10:
                total += b - a
                partial += (segment[a:b] > 0.35).sum()
                longest = max(longest, b - a)
    return dict(
        prolonged_ms=total * 40, partial_ms=partial * 40, longest_ms=longest * 40
    )


def index(raw, variant, visible, tick=TICK, core=CORE):
    if len(tick) != len(core) or len(tick) != len(raw) or len(tick) != len(variant):
        raise ValueError("Unmatched face observations")
    dense = np.bincount(tick // 32)[tick // 32] == 32
    cycles = (tick[-1] + 1) // 800
    uniform = (tick % 8 == 2) & (tick < 800 * cycles)
    origin = raw[uniform & (tick < 800)]
    if np.isfinite(origin).all(axis=1).sum() < 80:
        raise ValueError("Low first-cycle coverage")
    scales = np.nanpercentile(origin[:, :2], 90, axis=0)
    if not np.isfinite(scales).all() or min(scales) < 0.01:
        raise ValueError("Unusable aperture reference")
    use = visible & np.isfinite(raw + variant).all(axis=1)
    for name, v in (("original", raw), ("guarded", variant)):
        lid = np.mean(v[:, :2] / scales, axis=1)
        ok = np.isfinite(v).all(axis=1)
        for segment, m in [
            ("all", uniform),
            ("first", uniform & (tick < 4 * 800)),
            ("last", uniform & (tick >= (cycles - 4) * 800)),
            ("dense", dense),
        ]:
            q = use & m
            quiet = q & core
            if not q.any():
                raise ValueError("No matched samples")
            row = dict(
                arm=name,
                section=segment,
                n=int(m.sum()),
                untracked=int(sum(m & ~ok)),
                dim_pair=int(sum(m & ~visible)),
                paired=int(q.sum()),
                low_fraction=float(np.mean(lid[q] < 0.65)),
                aperture=np.median(lid[q]),
                quiet=int(quiet.sum()),
                open_fraction=float(np.mean(v[quiet, 2] > 0.08))
                if quiet.any()
                else np.nan,
            )
            if segment == "dense":
                row.update(duration(tick[q], lid[q]))
            yield row


def summary(root, folder, second):
    verify = json.loads((root / second / "complete.json").read_text()) if second else {}
    lookup = pd.read_csv(folder / "guard.csv")
    for key, seed, group in COHORT:
        rows = lookup[
            (lookup.key == key) & (lookup.seed == seed) & (lookup.group == group)
        ]
        if len(rows) != 2:
            if not second and rows.empty:
                continue
            raise ValueError("Missing matched pair")
        a, b = rows.base.iloc[0], rows.guarded.iloc[0]
        origin = light(root, a)
        visible = (
            np.minimum(origin, light(root, b))[TICK] >= np.median(origin[:800]) / 2
        )
        for mirror in range(1 + int(bool(second))):
            x, y = [measured(root, job, key, mirror, second) for job in (a, b)]
            if mirror and (verify.get(a) != len(x) or verify.get(b) != len(y)):
                raise ValueError("Missing mirrored recordings")
            for result in index(x, y, visible):
                yield dict(key=key, seed=seed, group=group, mirror=mirror, **result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("proof", type=Path)
    p.add_argument("second")
    a = p.parse_args()
    d = pd.DataFrame(summary(a.root, a.proof, a.second))
    save(a.proof / "face_long.csv", d)
    print(
        d[d.group != "dev"]
        .groupby(["section", "mirror", "arm"])[
            ["low_fraction", "open_fraction", "prolonged_ms", "partial_ms"]
        ]
        .median()
        .round(4)
    )


if __name__ == "__main__":
    main()
