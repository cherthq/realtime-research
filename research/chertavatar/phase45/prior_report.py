"""Check whether a better estimate of acoustic tokens also helps motion."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import contrast, tables
from .prior import ARMS


def score(rows):
    seen, targets, errors, frames = set(), {}, {}, []
    for r in rows:
        k = (r["portrait"], r["i"], r["method"])
        who, i, arm = k
        front, end = r["reads"]
        if (
            k in seen
            or (front["available"], end["available"]) != (23, 39)
            or not front["protected"]
        ):
            raise ValueError("Inconsistent acoustic read")
        seen.add(k)
        ident = (end["audio"], front["active"], end["original"])
        if targets.setdefault(i, ident) != ident:
            raise ValueError("Different original or committed sound")
        ae = end["proposed"]
        if errors.setdefault((i, arm), ae) != ae or min(ae, end["original"]) < 0:
            raise ValueError("Mismatched estimate")
        if (not front["active"] or arm == "plain") and ae != end["original"]:
            raise ValueError("Changed the no-op path")
        frames.append(
            dict(
                portrait=who,
                i=i,
                arm=arm,
                active=front["active"],
                padded=end["original"],
                estimate=ae,
                front=r["front"],
                back=r["back"],
            )
        )
    if seen != {
        (p, i, arm) for p in ("call02", "call07") for i in range(24) for arm in ARMS
    }:
        raise ValueError("Not a complete panel")
    x = pd.DataFrame(frames)
    if (
        not np.isfinite(x[["padded", "estimate", "front", "back"]]).all().all()
        or min(x.front.min(), x.back.min()) <= 0
    ):
        raise ValueError("Invalid error or clock")
    return x


def summarize(x, gate):
    records = []
    for arm, rows in x.groupby("arm"):
        active = rows[rows.active & rows.portrait.eq("call02")]
        if not len(active) or not active.padded.gt(0).all():
            raise ValueError("No usable reference")
        ratio = active.estimate / active.padded
        d = gate[gate.arm.eq("r" + arm)]
        if len(d) != 2 or set(d.portrait) != {"call02", "call07"}:
            raise ValueError("Incomplete visual check")
        records.append(
            dict(
                arm=arm,
                windows=len(active),
                aggregate=active.estimate.sum() / active.padded.sum(),
                median=ratio.median(),
                improved=ratio.lt(1).sum(),
                visual=d.passed.sum(),
                interior=d.interior8.min(),
                front95=rows.front.quantile(0.95),
                back95=rows.back.quantile(0.95),
                late=rows.front.gt(640).sum() + rows.back.gt(640).sum(),
            )
        )
    tab = pd.DataFrame(records)
    baseline = tab[tab.arm.isin(["plain", "earlier", "away"])]
    tab["better"] = tab["aggregate"].lt(baseline["aggregate"].min()) & tab["median"].lt(
        baseline["median"].min()
    )
    keep = tab[tab.better & tab.visual.eq(2) & tab.interior.ge(1.02) & tab.late.eq(0)]
    keep = keep.sort_values(["interior", "aggregate"], ascending=[False, True])
    tab["selected"] = tab.arm.eq(keep.iloc[0].arm if len(keep) else "")
    return tab


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("job")
    a = p.parse_args()
    spec = {"control": "timedev:plain", **{k: f"{a.job}:{k}" for k in ARMS}}
    tests = pd.DataFrame(contrast.states(a.root, spec))
    plain = tests[tests.label.eq("plain")]
    if (
        len(plain) != 1
        or not tests.n.eq(48).all()
        or not plain[["state", "rgb"]].eq(48).all().all()
    ):
        raise ValueError("Changed original replay")
    data = score(tables.lines(a.root / a.job / "blocks.jsonl"))
    tables.save(a.out / "prior_matches.csv", tests)
    tables.save(a.out / "prior_windows.csv", data)
    contrast.gate(
        a.root, a.out, "prior", "prior", "rplain", "rhythmprior", ("rearlier", "raway")
    )
    tab = summarize(data, pd.read_csv(a.out / "prior.csv"))
    tables.save(a.out / "prior_decision.csv", tab)
    print(tab.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
