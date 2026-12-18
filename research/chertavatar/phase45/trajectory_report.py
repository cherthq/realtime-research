"""Verify the two matched architecture controls, then apply frozen criteria."""

import argparse
from pathlib import Path

import pandas as pd

from . import contrast, tables
from .revision_report import qualify
from .trajectory import ARMS, POLICIES, active


def matches(frames, reference):
    """The comparison includes every published packet and both control arms."""
    timing = qualify(frames, ARMS)
    by_id = {(r["portrait"], r["i"], r["method"]): r for r in reference}
    if len(by_id) != len(reference):
        raise ValueError("Duplicate reference")
    for frame in frames:
        name = frame["method"]
        checked = frame["reads"][-1].get("constrained", [])
        if name in POLICIES:
            if checked != [i + 1 for i in active(name)]:
                raise ValueError("Missing solver constraints")
        else:
            row = by_id[frame["portrait"], frame["i"], name]
            if checked or any(frame[k] != row[k] for k in ("sha", "state", "reads")):
                raise ValueError("Mismatched original trajectory")
    return timing


def decision(table, timing):
    expected = {"r" + x for x in ARMS}
    if (
        set(table.arm) != expected
        or len(timing) != len(expected)
        or set(timing.arm) != expected
    ):
        raise ValueError("Missing arm")
    scores = []
    for arm, g in table.groupby("arm"):
        if set(g.portrait) != {"call02", "call07"} or len(g) != 2:
            raise ValueError("Incomplete development screen")
        misses = timing[timing.arm == arm].misses.iloc[0]
        scores.append(
            dict(
                arm=arm,
                min_motion=g.interior8.min(),
                max_motion=g.interior8.max(),
                peak_seam=max(g.block_err_p95.max(), g.half_err_p95.max()),
                late=misses,
                qualified=bool(
                    arm[1:] in POLICIES
                    and not misses
                    and g.passed.eq(1).all()
                    and g.interior8.between(1.02, 1.30).all()
                ),
            )
        )
    result = pd.DataFrame(scores)
    valid = result[result.qualified].sort_values(
        ["peak_seam", "min_motion"], ascending=[True, False]
    )
    result["selected"] = result.arm.eq(valid.iloc[0].arm if len(valid) else "")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("job")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    clock = matches(
        tables.lines(a.root / a.job / "blocks.jsonl"),
        tables.lines(a.root / "rewrite01/blocks.jsonl"),
    )
    print(clock.round(2).to_string(index=False))
    if a.pilot:
        return
    spec = {"control": "timedev:plain", **{k: f"{a.job}:{k}" for k in ARMS}}
    pair = pd.DataFrame(contrast.states(a.root, spec))
    if not clock.blocks.eq(48).all() or not pair.n.eq(48).all():
        raise ValueError("Incomplete sequence")
    tables.save(a.out / "path_clock.csv", clock)
    tables.save(a.out / "path_matches.csv", pair)
    contrast.gate(a.root, a.out, "path", "track", "rplain", "rhythmtrack", ("rrenew",))
    rank = decision(pd.read_csv(a.out / "path.csv"), clock)
    tables.save(a.out / "path_decision.csv", rank)
    print(rank.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
