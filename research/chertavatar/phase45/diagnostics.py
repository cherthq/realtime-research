"""Compact, auditable numerical controls for the main study."""

import json

import numpy as np
import pandas as pd

from .longitudinal import counterfactual
from .perturb import CELLS
from .tables import save


def layer_budget(records):
    from .work import PEAK

    expected = ("rows", "k", "m", "calls", "ops", "current_ops", "optimistic_ms")
    if list(records.columns) != ["arm", *expected] or set(records.arm) != {
        "split",
        "native",
    }:
        raise ValueError("Missing feed-forward controls")
    for arm, parts in (("native", 1), ("split", 2)):
        x = records.loc[records.arm == arm].reset_index(drop=True)
        if x.calls.sum() != 4 * 48 * 2 * parts or (x.rows < 768 // parts).any():
            raise ValueError("Changed schedule")
        # Reconstruct the expected workload independently of the logged duration.
        cost = x.m * (2 * x.k - 1) * x.calls
        floor = cost * (768 // parts)
        if not (
            (cost * x.rows == x.ops).all()
            and (floor == x.current_ops).all()
            and np.allclose(floor * 1e3 / PEAK, x.optimistic_ms)
        ):
            raise ValueError("Inconsistent arithmetic")
        yield {
            "arm": arm,
            "calls": x.calls.sum(),
            "measured_shape_ops": x.ops.sum(),
            "current_only_ops": x.current_ops.sum(),
            "peak_assumption": PEAK,
            "optimistic_ms": x.optimistic_ms.sum(),
        }


def discovery(root):
    for job in ("probe01", "probe02"):
        folder = root / job
        a = json.loads((folder / "complete.json").read_text())
        x = pd.read_csv(folder / "signals.csv")
        if (
            len(x) != a["rows"]
            or len(x) != a["samples"] * 20
            or x.duplicated(["i", "step", "code"]).any()
        ):
            raise ValueError("Partial probe")
        for i in range(104, 113):
            for step in range(5):
                y = x[(x.i == i) & (x.step == step)]
                if set(y.code) != set(range(4)):
                    raise ValueError("Missing time code")
                yield {
                    "source": a["source"],
                    "block": i,
                    "step": step,
                    "dc_max": y.dc.max(),
                    "code": int(y.loc[y.dc.idxmax(), "code"]),
                    "ac_min": y.ac.min(),
                    "low": y.low.min(),
                    "peak_before_107": x[(x.i < 107) & (x.step == step)].dc.max(),
                }


def swaps(folder, reference):
    t = pd.read_csv(folder / "noise.csv")
    meta = json.loads((folder / "complete.json").read_text())
    q, prev = meta["target"], meta["earlier"]
    if meta["test"] or q != 107 or meta["rows"] != len(t):
        raise ValueError("Need all branches")
    expected = {(x, x, "plain") for x in [q, *prev]}
    expected.update((a, b, c) for d in prev for a, b in ((d, q), (q, d)) for c in CELLS)
    p = t.set_index(["history", "donor", "arm"])
    if len(t) != len(expected) or set(p.index) != expected:
        raise ValueError("Unmatched draws")
    ref = reference.loc[reference.audio == q].set_index(["history", "noise"])
    for (a, b, c), x in p.iterrows():
        if c in ("all", "plain"):
            y = ref.loc[a, b]
            if abs(x["min"] - y["min"]) > 0.001 or x.dark_ticks != y.dark_ticks:
                raise ValueError("Failed to reproduce prior intervention")
        if c == "rest" and (
            x.unchanged < 1 or x["first"] != p.loc[(a, a, "plain"), "first"]
        ):
            raise ValueError("Rest treatment changed first block")
    return t.assign(job=folder.name)


def first(root, out, extended=False):
    save(out / "arithmetic.csv", layer_budget(pd.read_csv(root / "work01/work.csv")))
    opportunities = pd.read_csv(root / "opportunity.csv")
    opp = (
        opportunities.groupby(["job", "case"])
        .agg(
            phases=("phase", "nunique"),
            requests=("tick", "size"),
            fronts=("front", "sum"),
            eligible=("eligible", "sum"),
            peak_received=("available", "max"),
        )
        .reset_index()
    )
    if len(opp) != 6 or set(opp.phases) != {32}:
        raise ValueError("Missing turn opportunities")
    save(out / "admission.csv", opp)
    save(out / "onset_probe.csv", discovery(root))
    facts = pd.DataFrame(counterfactual(root, ["factor01", "factor02"]))
    save(out / "factor.csv", facts)
    for job in ("lidcheck", "lidclock"):
        x = pd.read_csv(root / job / "readout.csv")
        if not ((x.r.abs() <= 1) & (x.precision <= 1) & (x.recall <= 1)).all():
            raise ValueError("Invalid eyelid readout")
        save(out / (job + ".csv"), x)
    if extended:
        q = [
            swaps(root / job, facts.loc[facts.job == name])
            for name, job in (("factor01", "nzfirst"), ("factor02", "nzother"))
        ]
        save(out / "noise.csv", pd.concat(q, ignore_index=True))
