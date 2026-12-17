"""Paired omission effects in the unsplit renderer, with and without adaptation."""

import json

import numpy as np
import pandas as pd

from . import crossed_report as cr
from . import general_report as g
from . import solver_grid as grid

PRIOR = {job: data for job, data in cr.SCHEDULE.items() if data[2] == ("adaptive",)}
ARMS = ("base4", "late", "early", "bare", "base2")
DESIGNS = {**PRIOR, **grid.DESIGN}
KEYS = cr.GROUP
MOTION = ["torso", "seen", "tracked", "total"]


def confirm(root, job):
    path = root / job
    meta = json.loads((path / "protocol.json").read_text())
    exact = json.loads((path / "schedule.json").read_text())
    if not (
        meta["family"] == job
        and meta["adapter"] is False
        and exact["adapter"] is False
        and tuple(meta["schedule"]) == grid.levels(job)
        and np.array_equal(exact["levels"], np.asarray(grid.levels(job), np.float32))
    ):
        raise ValueError("Wrong diffusion schedule")


def export(root):
    extra, clocks, body = [], [], []
    for job, (original, n, _) in DESIGNS.items():
        label = {"method": {"adaptive": cr.adaptive_name(job, n)}}
        if job not in PRIOR:
            confirm(root, job)
            cr.match_noise(root, job, original)
            d, t = g.worksheet(root, job)
            extra.append(d.replace(label))
            clocks.append(t.replace(label))
        body.append(g.body_steps(root, job).replace(label))
    # Keep common endpoints even if an arm drops a track. Do not copy all the
    # original observations just to re-score a different common intersection.
    return {
        "solver_clips": pd.concat(extra, ignore_index=True),
        "solver_clocks": pd.concat(clocks, ignore_index=True),
        "solver_body": cr.pack_body(pd.concat(body, ignore_index=True), arms=ARMS),
    }


def omission(table):
    """Shapley decomposition for removing one or both nodes, plus LoRA."""
    four = table["base4"]
    early, late, bare = table["early"], table["late"], table["bare"]
    remove_high = ((late - four) + (bare - early)) / 2
    remove_low = ((early - four) + (bare - late)) / 2
    adapter = table["base2"] - bare
    if not np.allclose(remove_high + remove_low + adapter, table["base2"] - four):
        raise ValueError("Attribution failed to add up")
    return pd.DataFrame(
        {
            "omit_098": remove_high,
            "omit_042": remove_low,
            "interaction": bare - late - early + four,
            "adapter": adapter,
            "observed": table["base2"] - four,
        }
    )


def assemble(load):
    turns = load("cross_turns")
    service = load("cross_service")
    prior = turns[turns.job.isin(PRIOR)]
    metrics = pd.concat(
        [prior.drop(columns=MOTION), load("solver_clips")], ignore_index=True
    )
    body = load("solver_body")
    compare = prior.merge(body, on=KEYS, validate="1:1", suffixes=("_old", ""))
    if not (
        len(compare) == 160
        and compare.tracked.eq(compare.tracked_old).all()
        and compare.total.eq(compare.total_old).all()
    ):
        raise ValueError("Reference tracking mismatch")
    d = metrics.merge(body, on=KEYS, how="outer", validate="1:1")
    clock = pd.concat(
        [service[service.job.isin(PRIOR)], load("solver_clocks")], ignore_index=True
    )
    return cr.validate(d, clock, arms=ARMS, schedule=DESIGNS)


def check(load):
    full, t = assemble(load)
    d = full[full.person.isin(cr.PEOPLE)]
    panels = {"all": full, "transfer": d}
    for field in ("case", "shift"):
        panels.update({f"{field} {i}": x for i, x in d.groupby(field)})
    result = pd.concat(
        {
            label: cr.summarize(x, t[t["shift"].isin(x["shift"])], arms=ARMS)
            for label, x in panels.items()
        }
    )
    effects = pd.concat(
        {
            name: omission(table.droplevel(0).drop(columns=["quality", "passes"]).T)
            for name, table in result.groupby(level=0)
        }
    )
    return result, effects
