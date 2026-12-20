"""Validate the offline scheduling bound against the archived control clock."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["case", "stress", "phase"]
STAGES = ["voice", "context", "slot", "render", "overhead", "hold", "queue", "leading"]


def simulation(root, archive):
    a = pd.read_csv(root / "opportunities.csv")
    if (
        len(a) != 1024
        or a.duplicated(KEY + ["extra_ms"]).any()
        or set(a.extra_ms) != {0, 80}
    ):
        raise ValueError("Grid not paired")
    old = pd.concat([pd.read_csv(archive / f"slots{i}.csv") for i in [1, 2]])
    baseline = old[old["mode"] == "control"].set_index(KEY).sort_index()
    same = ["first", "stall", "late", "over_budget", "max_tail"]
    if len(baseline) != 512 or not baseline.index.is_unique:
        raise ValueError("Missing archived controls")
    for _, x in a.groupby("extra_ms"):
        q = x.set_index(KEY).sort_index()
        if not baseline.index.equals(q.index) or not np.array_equal(
            baseline[same].values, q[["base_" + c for c in same]].values
        ):
            raise ValueError("Control replay drift")
    yield from aggregate(a)


def aggregate(a):
    a = a.copy()
    if not np.allclose(a.base_first - a["first"], a.saved, rtol=0, atol=0.001):
        raise ValueError("Paired gains disagree")
    a["gain"] = a.saved > 0
    a["slow"] = a.saved < 0
    a["gap"] = a.base_stall > 0
    a["added"] = a.stall > a.base_stall
    a["added_late"] = a.late > a.base_late
    a["excess"] = a.over_budget > a.base_over_budget
    for (cost, stress, case), q in a.groupby(["extra_ms", "stress", "case"]):
        if not set(q.phase) == set(range(32)):
            raise ValueError("Offset missing")
        yield dict(
            extra_ms=cost,
            stress=stress,
            case=case,
            n=len(q),
            wins=q.gain.sum(),
            ties=(q.saved == 0).sum(),
            losses=q.slow.sum(),
            average_ms=q.saved.mean(),
            paired_median_ms=q.saved.median(),
            base_gap=q.gap.sum(),
            worse_gap=q.added.sum(),
            late=q.added_late.sum(),
            excess=q.excess.sum(),
            **{key: int((q.reason == key).sum()) for key in sorted(a.reason.unique())},
        )


def recordings(archive, proof):
    from .playback import load

    columns = [
        "mode",
        "name",
        "phase",
        "delay_ms",
        "gaps_ms",
        "annotated_lo",
        "annotated_hi",
    ]
    records = []
    for job in ["voice01", "voiceslot"]:
        trials = load(archive / job)
        stages = pd.json_normalize(trials.stages)
        records.append(
            pd.concat([trials[columns], stages[STAGES]], axis=1).assign(job=job)
        )
    t = pd.concat(records, ignore_index=True)
    if len(t) != 108 or not np.allclose(
        t[STAGES].sum(axis=1), t.delay_ms, rtol=0, atol=0.0001
    ):
        raise ValueError("Incomplete local delay decomposition")
    keys = ["job", "mode", "name", "phase"]
    c = pd.read_csv(proof / "turns.csv")
    q = t.merge(c, on=keys, how="left", validate="1:1", suffixes=("", "_old"))
    if not q.exact.eq(True).all():
        raise ValueError("Unverified recording")
    for key in ["delay_ms", "annotated_lo", "annotated_hi", "gaps_ms"]:
        if not np.allclose(q[key], q[key + "_old"], equal_nan=True, rtol=0, atol=0.01):
            raise ValueError("Archived clock changed")
    if not np.array_equal(
        q.name == "math", q.annotated_lo.notna() & q.annotated_hi.notna()
    ):
        raise ValueError("Word labels changed")
    return t.sort_values(keys)


def main():
    p = argparse.ArgumentParser()
    for name in ["archive", "root", "out"]:
        p.add_argument(name, type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    q = pd.DataFrame(simulation(a.root, a.archive))
    events = pd.read_csv(a.root / "opportunities.csv")
    fields = [
        "case",
        "stress",
        "phase",
        "extra_ms",
        "front_ms",
        "back_ms",
        "base_first",
        "base_stall",
        "base_late",
        "base_over_budget",
        "base_max_tail",
        "first",
        "stall",
        "late",
        "over_budget",
        "max_tail",
        "ticks",
        "headroom",
        "two_budget",
        "try_tick",
        "reason",
        "saved",
    ]
    events[fields].to_csv(a.out / "offsets.csv", index=False)
    q.to_csv(a.out / "slots.csv", index=False)
    t = recordings(
        a.archive, Path(__file__).resolve().parents[1] / "evidence" / "phase45"
    )
    t.to_csv(a.out / "local_clock.csv", index=False, float_format="%.6f")
    print(
        q.groupby(["extra_ms", "stress"])[
            ["n", "wins", "ties", "losses", "base_gap", "worse_gap", "late", "excess"]
        ]
        .sum()
        .to_string()
    )
    x = t[(t.job == "voiceslot") & (t["mode"] == "base7")]
    print(
        x[STAGES + ["delay_ms", "annotated_lo", "annotated_hi"]]
        .quantile([0.5, 0.95])
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    main()
