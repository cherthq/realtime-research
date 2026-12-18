"""Prespecified short replay decision and exact double-decode checks."""

from collections import defaultdict
import argparse
from pathlib import Path

import pandas as pd

from .checks import require
from .outcomes import paired
from .preview import LIMITS, METHODS, PREVIEW, retry
from .rescue import read
from .tables import save


def trace(src):
    config, records = read(src)
    require(config["source"] == "longraw4", "Trial source")
    for r in records:
        arm = r["arm"]
        decisions = r.get("decisions", [])
        if arm in METHODS:
            require(
                [x["start"] for x in decisions] == [0, 16]
                and r["actions"] == 2 * sum(s["accepted"] for s in decisions)
                and r["attempts"] == sum(s["tried"] for s in decisions)
                and r["level"] >= 1,
                "Incorrect preview times",
            )
            for v in decisions:
                require(
                    0 <= v["accepted"] <= v["tried"] <= 1
                    and v["tried"] == retry(arm, v["risk"], v.get("outside", 0))
                    and (not v["accepted"] or v["new"] <= 0.98 * v["risk"]),
                    "Bad correction",
                )
        else:
            require(not decisions and arm in ("plain", "weak"), "Unregistered arm")
        if arm in ("plain", "double"):
            require(r["actions"] == 0 and r["exact"] == 1, "Replay control")
        yield dict(
            arm=arm,
            boundary=r["start"],
            block=r["i"],
            attempts=r.get("attempts", 0),
            front=r["front"],
            back=r["back"],
            actions=r["actions"],
            exact=r["exact"],
            risk_front=decisions[0]["risk"] if decisions else 0,
            risk_back=decisions[-1]["risk"] if decisions else 0,
        )


def choose(rows, clock, selected=None, *, limits=False):
    early = selected is None
    sizes = {4: 6, 56: 11, 104: 12} if early else {1110: 15, 1144: 12, 1188: 17}
    initial = ["double", *LIMITS] if limits else list(PREVIEW)
    arms = ["plain", "weak"] + (initial if early else [selected])
    index = pd.MultiIndex.from_product([arms, sizes])
    require(
        rows.set_index(["arm", "boundary"])
        .index.sort_values()
        .equals(index.sort_values())
        and set(clock.arm) == set(arms),
        "Incomplete exposure trial",
    )
    totals = defaultdict(dict)
    require(
        not clock.duplicated(["arm", "boundary", "block"]).any()
        and clock[["front", "back"]].gt(0).all().all(),
        "Repeated or negative measurement",
    )
    for arm in arms:
        a = rows[rows.arm == arm].set_index("boundary").sort_index()
        c = clock[clock.arm == arm]
        require(
            a.blocks.to_dict() == c.groupby("boundary").size().to_dict() == sizes
            and a.matched.sum() == c.exact.sum()
            and a.codes.sum() == c.actions.sum()
            and all(
                set(c[c.boundary == i].block) == set(range(i, i + n))
                for i, n in sizes.items()
            ),
            "Changed clock",
        )
        if arm in ("plain", "double"):
            require(
                c.exact.eq(1).all()
                and c.actions.eq(0).all()
                and c.attempts.eq(2 if arm == "double" else 0).all(),
                "Bad reference",
            )
        miss = c[["front", "back"]].gt(640)
        totals[arm] = dict(
            arm=arm,
            changed=int(sum(a.blocks - a.matched)),
            healthy=int(sum(a.loc[[4, 56], "blocks"] - a.loc[[4, 56], "matched"]))
            if early
            else -1,
            actions=a.codes.sum(),
            retries=c.attempts.sum(),
            dark=a.dark_ticks.sum(),
            black=a.black_ticks.sum(),
            repeated=a.repeated_pairs.sum(),
            jumps=a.jump_ticks.sum(),
            missed=miss.sum().sum(),
            worst=c[["front", "back"]].max().max(),
            qualified=False,
        )
    base = totals["weak"]
    for arm, r in totals.items():
        if arm in (
            ("limit_mean", "limit_spread") if limits else ("inspect80", "inspect68")
        ):
            r["qualified"] = bool(
                r["missed"] == 0
                and r["jumps"] <= base["jumps"]
                and (r["healthy"] == 0 if early else r["changed"] < base["changed"])
                and all(
                    r[x] <= (0 if early else base[x])
                    for x in ("dark", "black", "repeated")
                )
            )
    report = pd.DataFrame(totals.values())
    winners = report[report.qualified].sort_values(["retries", "worst", "arm"])
    report["selected"] = report.arm.eq(winners.arm.iloc[0] if len(winners) else "")
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("early")
    p.add_argument("--late")
    p.add_argument("--limits", action="store_true")
    a = p.parse_args()
    prefix = "limit" if a.limits else "preview"
    selected = None
    for trial, name in [(a.early, "early"), (a.late, "late")]:
        if not trial:
            break
        if name == "late" and selected is None:
            raise ValueError("No early candidate")
        clock = pd.DataFrame(trace(a.root / trial))
        rows = pd.DataFrame(paired(a.root, [trial]))
        result = choose(rows, clock, selected, limits=a.limits)
        print(name)
        print(result.round(3).to_string(index=False))
        arms = result[result.selected].arm
        selected = arms.iloc[0] if len(arms) else None
        for label, d in [("clock", clock), ("results", rows), ("decision", result)]:
            save(a.out / f"{prefix}_{name}_{label}.csv", d)


if __name__ == "__main__":
    main()
