"""Verify shadow reads and the per-evaluation acoustic refresh clock."""

import argparse
import json
from pathlib import Path

from .arrival import Arrivals, initial
from .intervals import write
from .sequence import FS


def validate(arm, r):
    side = r["side"]
    model = Arrivals(arm, side, None)
    if arm == "plain" or arm.startswith("fixed") or arm.startswith("front") and side:
        if (
            r["refreshes"]
            or r["render_stages"]
            or r["available"] != [initial(arm, side)] * 4
        ):
            raise ValueError("Unexpected dynamic reads")
    else:
        clocks = r["render_stages"]
        if not clocks or clocks[0] != 0 or len(clocks) != 4:
            raise ValueError("Incomplete timing")
        count = sum(model.offer(step, stamp) for step, stamp in enumerate(clocks))
        if r["available"] != model.offsets or count != r["refreshes"]:
            raise ValueError("Read future sound or dropped refresh")


def read(src):
    def records(name):
        return [
            json.loads(t) for t in (src / (name + ".jsonl")).read_text().splitlines()
        ]

    preset = json.loads((src / "protocol.json").read_text())
    finish = json.loads((src / "complete.json").read_text())
    data = records("blocks")
    index = {(r["portrait"], r["method"], r["i"]): r for r in data}
    choices = preset.get("arms") or preset["modes"].split(",")
    if (
        finish["samples"] != len(data)
        or len(index) != len(data)
        or set(index)
        != {
            (k, m, i)
            for k in preset["portraits"].split(",")
            for m in choices
            for i in range(preset["blocks"])
        }
    ):
        raise ValueError("Mismatched samples")
    guards = records("guards")
    d = {g["portrait"]: (g["initial"], g["seed"]) for g in guards}
    if not d or len(d) != len(guards):
        raise ValueError("Initial state count")
    return preset, d, index


def audit(src, reference):
    spec, baseline, other = read(reference)
    protocol, guard, rows = read(src)
    if (
        protocol["pcm"] != spec["pcm"]
        or protocol["steps"] != spec["steps"]
        or protocol["blocks"] != spec["blocks"]
        or protocol["kind"] != "context"
        or protocol["seed"] != spec["seed"]
        or not guard.items() <= baseline.items()
    ):
        raise ValueError("Different fixture or warm state")
    for (key, tag, i), r in rows.items():
        b = other[key, "fast", i]
        if (
            r["state"][0] != (89 + 32 * (i + 1)) * FS
            or r["state"][:6] != b["state"][:6]
            or [q["side"] for q in r["reads"]] != [0, 16]
        ):
            raise ValueError("Lost clock, audio, sink or noise")
        for q in r["reads"]:
            validate(tag, q)
        if tag in ("plain", "check") and (
            r["sha"] != b["sha"] or r["state"] != b["state"]
        ):
            raise ValueError("Broken matched control")
        prefix_info, rgt = r["reads"]
        yield {
            "job": src.name + tag,
            "key": key,
            "i": i,
            "arm": "fast",
            "steps": 4,
            "seed": guard[key][1],
            "initial": 1,
            "noise": 1,
            "rgb": int(r["sha"] == b["sha"]),
            "ms": r["ms"],
            "front": r["front"],
            "back": r["back"],
            "prefix": "",
            "left": prefix_info["available"][0],
            "right": rgt["available"][0],
            "front_final": prefix_info["available"][-1],
            "back_final": rgt["available"][-1],
            "front_refresh": prefix_info["refreshes"],
            "back_refresh": rgt["refreshes"],
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("control", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write(args.output, audit(args.directory, args.control))


if __name__ == "__main__":
    main()
