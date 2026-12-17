"""Render a small private comparison at the original, unshifted restart."""

import hashlib
import json

import numpy as np
from inputs import ROOT
from score import rows

from phase1_review import write_comparison


def compare(output, panels):
    images = []
    restart = offset = None
    for folder, method, label in panels:
        job = ROOT.parent / folder
        ledger = rows(job / "clips.jsonl")
        if len(ledger) != json.loads((job / "complete.json").read_text())["clips"]:
            raise ValueError("Incomplete video set")
        (record,) = [
            r
            for r in ledger
            if r["key"] == "case-1-call07" and r["shift"] == 0 and r["method"] == method
        ]
        tick = round(record["pause"][1] * 25)
        if restart is not None and (restart, offset) != (tick, record["offset"]):
            raise ValueError("Mismatched restart")
        restart, offset = tick, record["offset"]
        path = job / (record["digest"] + ".npy")
        frames = np.load(path, mmap_mode="r", allow_pickle=False)
        if hashlib.sha256(frames).hexdigest() != record["digest"]:
            raise ValueError("Changed frame content")
        images.append((label, frames))
    write_comparison(ROOT, images, offset, restart, output, width=384)


if __name__ == "__main__":
    compare(
        "restart",
        [
            ("matched", "two", "Joint"),
            ("matched", "16+7", "16 + 7"),
            ("cue32", "cue7", "16 + 7 with cue"),
        ],
    )
    compare(
        "lookahead",
        [
            ("window", "16+7", "16 + 7"),
            ("window", "16+3", "16 + 3"),
            ("window", "16+0", "16 + 0"),
        ],
    )
    (ROOT / "complete.json").write_text(json.dumps({"clips": 2, "private": True}))
