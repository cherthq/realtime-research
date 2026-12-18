"""Test rare pre-publication retries against the original long controls."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .checks import require
from .preview import LIMITS, retry
from .tables import lines, save
from .validation import matched


def activity(src, method):
    decisions = []
    for i, block in enumerate(lines(src / "blocks.jsonl")):
        pair = block["decisions"]
        require(
            i == block["i"]
            and [z["start"] for z in pair] == [0, 16]
            and block["actions"] == 2 * sum(z["accepted"] for z in pair)
            and block["attempts"] == sum(z["tried"] for z in pair),
            "Changed decision schedule",
        )
        for z in pair:
            require(
                0 <= z["accepted"] <= z["tried"] <= 1
                and retry(method, z["risk"], z["outside"]) == z["tried"]
                and (not z["accepted"] or z["new"] <= 0.98 * z["risk"]),
                "Decoder comparison inconsistent",
            )
            if z["tried"]:
                side = "front" if not z["start"] else "back"
                decisions.append(dict(block=i, side=side, ms=block[side], **z))
    return decisions


def compare(root, source, incumbent, name):
    cfg = json.loads((root / name / "protocol.json").read_text())
    first = json.loads((root / source / "complete.json").read_text()).get("recorded")
    current = json.loads((root / name / "complete.json").read_text()).get("recorded")
    require(
        cfg["guard"] in LIMITS
        and cfg["record_rng"]
        and current
        and (not first or current == first),
        "Random stream changed",
    )
    report = pd.DataFrame(matched(root, [(source, incumbent), (source, name)]))
    keep = report.job.eq(report.guarded)
    report["changed"] = (report.n - report.untouched).where(keep, 0)
    report["edited"] = report.blocks_with_action.where(keep, 0)
    report = report[keep | report.guarded.eq(name)]
    require(
        list(report.job) == [incumbent, source, name]
        and report.method.iloc[0] == "weak",
        "Comparison not paired",
    )
    decisions = activity(root / name, cfg["guard"])
    return report[
        [
            "key",
            "seed",
            "job",
            "frames",
            "changed",
            "edited",
            "dark_ticks",
            "black_ticks",
            "bright_ticks",
            "jump_ticks",
            "frozen",
            "packet_late",
            "median",
            "p95",
            "display_jumps",
            "display_dark_ticks",
        ]
    ].reset_index(drop=True), decisions


def passed(report):
    a, _, b = report.to_dict("records")
    keys = ["frozen", "jump_ticks", "dark_ticks", "black_ticks"]
    return bool(
        all(b[k] <= a[k] for k in keys)
        and b["packet_late"] == 0
        and b["changed"] < a["changed"]
        and b["edited"] > 0
    )


def verify(root, job, name):
    cfg = json.loads((root / job / "protocol.json").read_text())
    check = json.loads((root / job / "complete.json").read_text())
    records = lines(root / job / "trials.jsonl")
    require(
        cfg["new"] == name
        and cfg["block"] == check["first"]
        and check["verified"]
        and check["edited"]
        and len(records) == check["trials"] == 6,
        "Wrong retry",
    )
    q = pd.DataFrame(records)
    require(
        list(q.order) == [0, 0, 0, 1, 1, 1]
        and list(q.name) == ["original", "alternate"] * 3
        and q.groupby("name")[["rgb", "state"]].nunique().eq(1).all().all()
        and q[["rgb", "state"]].nunique().eq(2).all(),
        "Failed branch restoration",
    )
    t = q[["order", "name", "front_ms", "back_ms"]].copy()
    t["quiet_origin"] = int(check["original_quiet"])
    t["block"] = check["first"]
    return t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("new")
    p.add_argument("--verify")
    a = p.parse_args()
    t, d = compare(a.root, "longraw4", "longprotect", a.new)
    save(a.out / "retry_development.csv", t)
    if d:
        save(a.out / "retry_events.csv", d)
    print(t.to_string(index=False))
    print("Trajectory passed", passed(t), len(d))
    if a.verify:
        v = verify(a.root, a.verify, a.new)
        save(a.out / "retry_replay.csv", v)
        print(v.to_string(index=False))
        print(
            "Eligible for transfer",
            passed(t) and v[["front_ms", "back_ms"]].max().max() <= 640,
        )


if __name__ == "__main__":
    main()
