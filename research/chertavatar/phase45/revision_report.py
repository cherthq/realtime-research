"""Check causality and the pre-set development criteria for hidden renewal."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import contrast, tables
from .revision import ARMS, decisions


def qualify(frames, arms=ARMS):
    """A block starts with the identical causal prefix on identical state."""
    reference = {}
    by_arm = {a: [] for a in arms}
    for frame in frames:
        person, i, arm = frame["portrait"], frame["i"], frame["method"]
        _, changed = decisions(arm)
        front, back = frame["reads"]
        if (
            not front["protected"]
            or (front["available"], back["available"]) != (23, 39)
            or front["cue_ticks"] != 16
            or back["cue_ticks"] != (32 if changed else 16)
            or len(front["frame"]) != 64
            or not 0 < min(frame["front"], frame["back"]) <= frame["ms"]
            or abs(frame["front"] + frame["back"] - frame["ms"]) > 0.002
        ):
            raise ValueError("Invalid two-packet record")
        key = (person, arm)
        expected, before = reference.get(key, (0, "opening"))
        if i != expected:
            raise ValueError("Missing state transition")
        prefix = (person, i, before)
        if reference.setdefault(prefix, front["frame"]) != front["frame"]:
            raise ValueError("First packet changed before new speech arrived")
        reference[key] = (i + 1, tuple(frame["state"]))
        by_arm[arm].append((frame["front"], frame["back"]))
    results = []
    for name, values in by_arm.items():
        packets = np.asarray(values)
        front95, back95 = np.quantile(packets, 0.95, axis=0)
        results.append(
            dict(
                arm="r" + name,
                blocks=len(packets),
                front95=front95,
                back95=back95,
                worst=packets.max(),
                misses=(packets > 640).sum(),
            )
        )
    return pd.DataFrame(results)


def rank(conditions, timing):
    passing = []
    keys = {"r" + name for name in ARMS}
    if set(conditions.arm) != keys or set(timing.arm) != keys or len(timing) != 4:
        raise ValueError("Missing method")
    for name, g in conditions.groupby("arm"):
        if len(g) != 2 or set(g.portrait) != {"call02", "call07"}:
            raise ValueError("Portrait mismatch")
        times = timing[timing.arm == name].iloc[0]
        least = g.interior8.min()
        passing.append(
            dict(
                arm=name,
                worst_interior=least,
                late=times.misses,
                slower95=max(times.front95, times.back95),
                usable=bool(
                    g.passed.eq(1).all() and least >= 1.02 and not times.misses
                ),
            )
        )
    t = pd.DataFrame(passing)
    control = t[(t.arm == "rrecount") & t.usable]
    eligible = t[t.usable & t.arm.isin(("rrenew", "rcombined"))]
    if len(control):
        eligible = eligible[eligible.worst_interior > control.worst_interior.max()]
    winners = sorted(
        eligible.itertuples(),
        key=lambda x: (-x.worst_interior, x.slower95, x.arm != "rrenew"),
    )
    t["selected"] = t.arm.eq(winners[0].arm if winners else "")
    return t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("job")
    a = p.parse_args()
    specs = {"control": "timedev:plain", **{s: f"{a.job}:{s}" for s in ARMS}}
    panel = pd.DataFrame(contrast.states(a.root, specs))
    expected = panel[panel.label == "plain"]
    if not panel.n.eq(48).all() or not expected[["state", "rgb"]].eq(48).all().all():
        raise ValueError("Unmatched clock or reference")
    timing = qualify(tables.lines(a.root / a.job / "blocks.jsonl"))
    if not timing.blocks.eq(48).all():
        raise ValueError("Incomplete trials")
    tables.save(a.out / "revision_setup.csv", panel)
    tables.save(a.out / "revision_clock.csv", timing)
    contrast.gate(
        a.root, a.out, "revision", "renew", "rplain", "rhythmrenew", ("rrecount",)
    )
    ranked = rank(pd.read_csv(a.out / "revision.csv"), timing)
    tables.save(a.out / "revision_rank.csv", ranked)
    print(ranked.to_string(index=False))


if __name__ == "__main__":
    main()
