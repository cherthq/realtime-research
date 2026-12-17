"""Check seeds, priming, sound hashes, RGB storage and true media endpoints."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def rows(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def legacy(person, src):
    data = rows(src / "guards.jsonl")
    (original,) = [r for r in data if r["portrait"] == person]
    return original


def audit(src):
    from phase3.waveform import waveform

    if not (src / "complete.json").exists():
        raise ValueError(src.name)
    meta = json.loads((src / "protocol.json").read_text())
    n = meta["blocks"]
    if (
        n != 24
        or meta["seed"] != 921401
        or hashlib.sha256(waveform(n).tobytes()).hexdigest() != meta["pcm"]
    ):
        raise ValueError("Protocol mismatch")
    ctrl = Path(os.environ["CHERT_PREV"]) / ("lineage" + str(meta["steps"]))
    if not (ctrl / "complete.json").exists():
        raise ValueError("Missing control")
    orig = json.loads((ctrl / "protocol.json").read_text())
    if meta["pcm"] != orig["pcm"]:
        raise ValueError("Source mismatch")
    prior = {
        (r["portrait"], r["i"]): r
        for r in rows(ctrl / "blocks.jsonl")
        if r["method"] == "adaptive"
    }
    done = set()
    for r in rows(src / "blocks.jsonl"):
        who = r["portrait"]
        a, b = legacy(who, ctrl), legacy(who, src)
        if (a["initial"], a["seed"]) != (b["initial"], b["seed"]) and not meta.get(
            "bare"
        ):
            raise ValueError(("Different initial state", who))
        if (who, r["method"], r["i"]) in done:
            raise ValueError("Duplicate")
        done.add((who, r["method"], r["i"]))
        t = prior[who, r["i"]]
        if t["noise"] != r["state"][2]:
            raise ValueError(("Different draws", who, r["i"]))
        if r["state"][0] != (89 + 32 * (r["i"] + 1)) * 1920:
            raise ValueError("Clock mismatch")
        yield {
            "job": src.name,
            "key": who,
            "i": r["i"],
            "arm": r["method"],
            "steps": meta["steps"],
            "seed": a["seed"],
            "initial": int(a["initial"] == b["initial"]),
            "noise": int(t["noise"] == r["state"][2]),
            "rgb": int(t["sha"] == r["sha"]),
            "ms": r["ms"],
            "front": r["front"],
            "back": r["back"],
            "prefix": r["prefix_bytes"],
        }
    if (
        len(done)
        != len(meta["portraits"].split(",")) * len(meta["modes"].split(",")) * n
    ):
        raise ValueError("Unexpected count")


def main():
    from inputs import ROOT

    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+")
    a = ap.parse_args()
    data = []
    for job in a.jobs:
        z = list(audit(ROOT.parent / job))
        data.extend(z)
        print(
            job,
            len(z),
            sum(r["rgb"] for r in z),
            np.round(
                np.percentile(
                    [[r[k] for k in ["ms", "front", "back"]] for r in z],
                    [50, 95, 100],
                    axis=0,
                ),
                3,
            ),
        )
    with (ROOT / "clocks.csv").open("x", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    (ROOT / "complete.json").write_text(json.dumps({"rows": len(data)}))


if __name__ == "__main__":
    main()
