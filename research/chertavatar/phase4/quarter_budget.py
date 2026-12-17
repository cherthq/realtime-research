"""Conditional playout bounds for a fixed input budget at each rendering phase."""

import numpy as np
import pandas as pd

from . import frontier
from .quarter_input import BUDGETS, REPEAT_BLOCKS, REPEAT_TICKS, check_budget

CONFIGS = {
    "joint": frontier.CONFIG["joint"],
    **{name: (8, 8, 0, limits) for name, limits in BUDGETS.items()},
}


def services(p, controls=("joint", "rolling8"), *, repeat=False):
    parts = []
    for mode, ticks in zip(controls, (16, 8), strict=True):
        x = p[p.method.eq(mode)].sort_values(["key", "shift", "tick"])
        blocks = REPEAT_BLOCKS if repeat else 160
        expected = x["shift"].map(REPEAT_TICKS) if repeat else 160
        if (
            len(x) != blocks * 32 // ticks
            or x.duplicated(["key", "shift", "tick"]).any()
            or not x.tick.mod(ticks).eq(0).all()
            or not x.groupby(["key", "shift"])
            .tick.transform("size")
            .eq(expected // ticks)
            .all()
            or not x.tick.between(0, expected - ticks).all()
        ):
            raise ValueError("Incomplete service trace")
        parts.append(
            pd.DataFrame(
                {
                    "ticks": ticks,
                    "offset": x.tick % 32,
                    "ms": x.ms,
                    "block": np.arange(len(x)) // (32 // ticks),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def bounds(a, p, methods=None, controls=("joint", "rolling8"), *, repeat=False):
    blocks = REPEAT_BLOCKS if repeat else 160
    for limits in BUDGETS.values():
        check_budget(limits)
    result = frontier.solve(
        a,
        services(p, controls, repeat=repeat),
        configs=CONFIGS,
        methods=methods,
        sizes=((16, blocks), (8, blocks)),
    )
    return frontier.summarize(result)


def check(load):
    summary = bounds(load("availability"), load("preview_speed"))
    public = load("quarter_limits").reset_index(drop=True)
    groups = ["service", "extra", "method"]
    if not (
        summary[groups].equals(public[groups])
        and np.allclose(
            summary.drop(columns=groups), public.drop(columns=groups), rtol=0, atol=1e-5
        )
    ):
        raise ValueError("Different feasibility calculation")
    primary = summary[summary.service.eq(95) & summary.extra.eq(160)].copy()
    primary["eligible"] = primary.mean_gain.ge(200) & primary.later.eq(0)
    return primary


def observed(load, *, repeat=False):
    results = []
    for label in ("startMore",) if repeat else BUDGETS:
        x = bounds(
            load("availability"),
            load("recheck_speed" if repeat else "preview_speed"),
            methods=("joint", label),
            controls=("joint", label),
            repeat=repeat,
        )
        results.append(x[(x.service == 95) & (x.extra == 160) & (x.method == label)])
    return pd.concat(results, ignore_index=True)
