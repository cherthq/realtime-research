"""Verify the early intervention, then inspect the other origination points."""

import argparse
from pathlib import Path

import pandas as pd
import numpy as np

from .noise_axis import CELLS
from .tables import save


def checked(job, reference):
    rows = pd.read_csv(job / "noise.csv")
    # These are interventions in *a single draw*. Multiple transfers of its
    # statistics do not provide independent samples or an incidence estimate.
    donors = (32, 57, 82)
    expected = {(t, t, "plain") for t in (107, *donors)}
    expected.update(
        (a, b, m) for t in donors for a, b in [(107, t), (t, 107)] for m in CELLS
    )
    index = ["history", "donor", "arm"]
    table = rows.set_index(index)
    if set(table.index) != expected or len(table) != len(expected):
        raise ValueError("Missing factorial condition")
    for key, r in table.loc[rows["arm"].isin(["plain", "dc"]).to_numpy()].iterrows():
        original = reference.loc[key]
        if (
            r["dark_ticks"] != original["dark_ticks"]
            or abs(original["min"] - r["min"]) > 0.001
            or (key[-1] == "plain" and r.unchanged != 4)
        ):
            raise ValueError("Intervention did not reproduce primary")
    return rows.assign(job=job.name)


def onsets(folder):
    x = pd.read_csv(folder / "draws.csv")
    idx = x.block * 4 + x.code
    if (
        not np.array_equal(idx.to_numpy(), np.arange(1407 * 4))
        or not np.isfinite(x.to_numpy()).all()
    ):
        raise ValueError("Missing one or more stochastic inputs")
    alarm = x.level > 3.0
    bad = x.dark > 0
    # Adjacent dark codes count as one continuous episode. We intentionally
    # inspect all cases, including the event used to select the condition.
    starts = np.flatnonzero(bad & ~bad.shift(1, fill_value=False))
    for i in starts:
        window = x.iloc[max(0, i - 4) : i + 1]
        q = window.loc[window.level.idxmax()]
        j = x.iloc[i]
        yield dict(
            job=folder.name,
            block=int(j.block),
            code=int(j.code),
            exposure_ratio=j.ratio,
            earlier_max=q.level,
            lead_codes=i - int(q.name),
            later=int(i >= 4 * 122),
            earlier_min=window.level.min(),
            sham_max=window.rotated.max(),
            tint_max=window.tint.max(),
            norm_max=window.total.max(),
            before_alarms=alarm[:i].sum(),
            alarms=alarm.sum(),
            total=len(x),
            peak=x.level.max(),
            minimum=x.level.min(),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("names", nargs="+")
    a = p.parse_args()
    original = pd.read_csv(a.out / "noise.csv")
    runs = []
    events = []
    for name in a.names:
        job, source = name.split(":")
        ref = original.loc[original.job == source].set_index(
            ["history", "donor", "arm"]
        )
        runs.append(checked(a.root / job, ref))
        events.extend(onsets(a.root / job))
    data = pd.concat(runs, ignore_index=True)
    save(a.out / "noise_axis.csv", data)
    save(a.out / "draw_events.csv", events)
    c = data.assign(transfer=np.where(data.history == 107, "out", "in"))
    print(
        c.groupby(["arm", "transfer"])
        .dark_ticks.agg(["sum", lambda t: (t > 0).sum()])
        .unstack()
        .to_string()
    )
    print(
        pd.DataFrame(events)[
            ["job", "block", "code", "earlier_max", "lead_codes", "alarms"]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
