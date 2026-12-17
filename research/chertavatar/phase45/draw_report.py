"""Evaluate locked projection tests without fitting to any video."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .tables import save
from .validation import COHORT, CYCLE


def rank_auc(scores, pos):
    """Mann-Whitney discrimination with 0.5 credit for ties."""
    if not len(scores) == len(pos) or not np.isfinite(scores).all():
        raise ValueError("Missing or misaligned draws")
    yes, no = np.sort(scores[pos]), np.sort(scores[~pos])
    if not len(yes) or not len(no):
        return None
    wins = np.searchsorted(no, yes, side="left") + np.searchsorted(
        no, yes, side="right"
    )
    return float(wins.mean() / (2 * len(no)))


def outcomes(dark, values, first=CYCLE):
    if not 1 <= first < len(dark) - 1 or len(dark) != len(values):
        raise ValueError("Bad horizon")
    idx = np.arange(first, len(dark) - 1)
    idx = idx[~dark[idx - 1]]
    target = dark[idx] | dark[idx + 1]
    onsets = np.flatnonzero(dark & ~np.roll(dark, 1))
    onsets = onsets[onsets >= first]
    valid = np.zeros(len(dark), bool)
    valid[idx] = True
    flagged = valid & (values > 3.0)
    hits = flagged[onsets] | flagged[onsets - 1]
    return dict(
        positive=int(target.sum()),
        negative=int((~target).sum()),
        auc=rank_auc(values[idx], target),
        openings=len(onsets),
        caught=int(hits.sum()),
        false=int((flagged[idx] & ~target).sum()),
        flagged=int(flagged.sum()),
    )


def rows(tbl, raw):
    for job, f in tbl.groupby("job"):
        x = f.iloc[0]
        key = (x.key, int(x.seed))
        cohorts = {(k, s): t for k, s, t in COHORT}
        if key not in cohorts or f.key.nunique() != 1 or f.seed.nunique() != 1:
            raise ValueError("Invalid cohort")
        if not np.array_equal(4 * f.block + f.code, np.arange(5628)):
            raise ValueError("Incomplete samples")
        ref = raw[raw.name == job]
        if (
            len(ref) != 1
            or ref.iloc[0].key != x.key
            or abs(f.dark.sum() / 25 - ref.iloc[0].dark_s) > 0.001
        ):
            raise ValueError("Exposure table differs from projection study")
        dark = f.dark.to_numpy().reshape(-1, 4).sum(1) > 0
        for name, v in [
            ("level", f.level),
            ("inverse", -f.level),
            ("rotated", f.rotated),
            ("tint", f.tint),
            ("total", f.total),
        ]:
            a = outcomes(dark, v.to_numpy().reshape(-1, 4).max(1))
            if name in ("tint", "total"):
                for k in ("false", "flagged", "caught"):
                    a[k] = None
            yield dict(
                job=job, key=x.key, seed=x.seed, group=cohorts[key], score=name, **a
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    meta = json.loads((a.root / "complete.json").read_text())
    t = pd.read_csv(a.root / "draws.csv")
    if (
        len(t) != meta["codes"]
        or len(t) != 10 * 5628
        or len(meta["pairs"]) != 10
        or t.job.nunique() != 10
        or t.key.nunique() != 10
    ):
        raise ValueError("Incomplete projection audit")
    d = pd.DataFrame(rows(t, pd.read_csv(a.out / "exposure.csv")))
    save(a.out / "draw_validation.csv", d)
    print(d[d.score == "level"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
