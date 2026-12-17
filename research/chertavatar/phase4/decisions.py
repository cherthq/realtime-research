"""Preserve failed policies alongside the two timing panels and the speech replays."""

import numpy as np
import pandas as pd

from phase3.records.common import cohort
from phase3.records.playout import playback

from . import waiting

VETO = ("joint7", "paced7", "guard20", "guard40", "guard80")
FINAL = ("joint7", "choose20", "choose40")
MODES = ("joint7", "choose40")
JOBS = ("reserve", "reserve2")
STOP = "reservecut"
SHADOW = (*VETO, *FINAL[1:])
PLACEMENTS = ("case", "phase", "front", "suffix")
PROFILES = ((0.30, 0.19), (0.33, 0.22), (0.37, 0.25))


def summarize(d):
    cohort(
        d.assign(speed=list(zip(d.front, d.suffix, strict=True))),
        case=waiting.SOURCES,
        phase=range(0, 32, 4),
        speed=PROFILES,
        mode=SHADOW,
    )
    if not (
        np.isfinite(d.drop(columns=["case", "mode"])).all().all()
        and d.wait_ms.gt(0).all()
        and d.stalls_ms.ge(0).all()
        and d.late.ge(0).all()
        and d.admitted.ge(0).all()
        and d.padded.between(0, 8).all()
        and d.padded[d.admitted.eq(0)].eq(0).all()
        and d.admitted[d["mode"].eq("joint7")].eq(0).all()
    ):
        raise ValueError("Invalid recorded-release replay")
    idx = list(PLACEMENTS)
    ref = d[d["mode"].eq("joint7")][[*idx, "wait_ms", "stalls_ms"]]
    g = d.merge(ref, on=idx, validate="m:1", suffixes=("", "_base"))
    return (
        g.assign(
            ms=g.wait_ms_base - g.wait_ms,
            earlier=g.wait_ms < g.wait_ms_base - 0.05,
            later=g.wait_ms > g.wait_ms_base + 0.05,
            worsened=g.stalls_ms > g.stalls_ms_base + 0.05,
        )
        .groupby("mode")
        .agg(
            earlier=("earlier", "sum"),
            later=("later", "sum"),
            gain=("ms", "mean"),
            worst=("ms", "min"),
            late=("late", "sum"),
            added=("worsened", "sum"),
        )
    )


def simulation(root):
    tables = {}
    for name, modes in [("veto", VETO), ("choose", FINAL)]:
        t = []
        for k in (1, 2):
            f = pd.read_csv(root / f"{name}{k}.csv")
            t.append(waiting.simulation(f, k + 2, modes))
        tables[name] = pd.concat(t, ignore_index=True)
    v = pd.read_csv(root / "tape1.csv")
    if not (
        v.transport.eq(0).all()
        and v.packet_ms.eq(0).all()
        and v.challenge.eq("normal").all()
        and v.deadline_guard.eq(0).all()
        and v.active_reserve.eq(0.30).all()
        and v.replace_reserve.eq(0.14).all()
        and v.continuation_lead.eq(4).all()
    ):
        raise ValueError("Changed trace simulation")
    tables["shadow"] = v[
        [*PLACEMENTS, "mode", "wait_ms", "stalls_ms", "late", "admitted", "padded"]
    ]
    return tables


def audit(veto, choose, shadow):
    for d, modes in ((veto, VETO), (choose, FINAL)):
        waiting.verify_simulation(d, {3: modes, 4: modes})
        print(
            d.groupby(["grid", "mode"])
            .agg(
                n=("n", "sum"),
                earlier=("earlier", "sum"),
                later=("later", "sum"),
                mean_gain=("mean_gain", "mean"),
                longer=("longer", "sum"),
                late=("late", "sum"),
            )
            .round(2)
        )
    print(summarize(shadow).round(2))


def export(root):
    d = playback(root, JOBS, (STOP,), control=MODES[0])
    d["source"] = pd.concat(
        [waiting.source_control(root, j, MODES, i * 2) for i, j in enumerate(JOBS)]
    )
    d["cut_source"] = waiting.source_control(root, STOP, MODES)
    return {**simulation(root), **{"reserve_" + k: v for k, v in d.items()}}
