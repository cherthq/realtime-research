"""Sensitivity to who speaks and whose portrait appears on screen.

Keep both starting alignments inside each cell together. Resample whole
recordings and whole portraits independently, keeping their Cartesian product.
The resulting interval is descriptive with only four underlying recordings.
"""

import numpy as np
import pandas as pd

from . import crossed_report as cr

PAIRS = (
    ("base4", "base2"),
    ("base2", "joint"),
    ("joint", "hold28"),
    ("base4", "hold28"),
)
SEED = 20261217


def draws(n, n_person, n_recording, offsets):
    if min(n, n_person, n_recording, offsets) < 1:
        raise ValueError("Missing row, column or repeated condition")
    rng = np.random.default_rng(SEED)
    read = rng.integers(n_recording, size=(n, n_recording, 1))
    face = rng.integers(n_person, size=(n, 1, n_person))
    at = (read * n_person + face).reshape(n, -1, 1) * offsets
    return (at + np.arange(offsets)).reshape(n, -1)


def paired(ref, x, ix):
    if not x.index.equals(ref.index):
        raise ValueError("Mismatched paired order")

    def score(f):
        return np.asarray(f, dtype=float)[ix]

    def diff(col):
        return score(x[col] - ref[col])

    changes = {
        "render_ms": diff("ms").mean(1),
        "quiet_ms": diff("duration80").mean(1),
        "active_pp": 100 * diff("active_miss").sum(1) / score(x.reference_n).sum(1),
        "lag_ms": score(x.lag_ms.abs() - ref.lag_ms.abs()).mean(1),
        "musiq": np.median(diff("technical"), axis=1),
        **{a: np.median(score(x[a] / ref[a]), axis=1) for a in ("head", "torso")},
    }
    rows = {}
    for k, d in changes.items():
        if not np.isfinite(d).all():
            raise ValueError("Undefined recording or motion contrast")
        lo, hi = np.quantile(d[1:], [0.025, 0.975])
        rows[k] = [d[0], lo, hi]
    return pd.DataFrame.from_dict(
        rows, orient="index", columns=["estimate", "low", "high"]
    )


def check(load, n=10000):
    data, t = cr.validate(load("cross_turns"), load("cross_service"))
    d = data[data.person.isin(cr.PEOPLE)].copy()
    costs = t.groupby(cr.GROUP).total.mean().rename("ms")
    d = d.merge(costs, on=cr.GROUP, validate="1:1")
    columns = ["case", "person", "shift"]
    expected = pd.MultiIndex.from_product(
        [range(1, 5), sorted(cr.PEOPLE), sorted(cr.SHIFTS)], names=columns
    )
    by_arm = {}
    for arm, p in d.groupby("method"):
        table = p.set_index(columns).sort_index()
        if not table.index.equals(expected) or table.torso.isna().any():
            raise ValueError("Need a fully crossed transfer cohort")
        by_arm[arm] = table
    ix = np.vstack(
        [np.arange(len(expected)), draws(n, len(cr.PEOPLE), 4, len(cr.SHIFTS))]
    )
    return pd.concat(
        {(a, b): paired(by_arm[a], by_arm[b], ix) for a, b in PAIRS},
        names=["from", "to", "outcome"],
    )
