"""Post hoc fixed scene checks for Brick room where the small shirt patch misses changes."""

import csv
import json
import sys

import cv2
import numpy as np
from inputs import ROOT
from score import sha


def summarize(folder):
    meta = json.loads((folder / "protocol.json").read_text())
    assert meta["who"] == "call07"
    index = {
        (r["arm"], r["i"]): r["sha"]
        for r in map(json.loads, (folder / "blocks.jsonl").read_text().splitlines())
    }
    for arm in meta["arms"]:
        traces = []
        for i in range(480):
            rgb = np.load(folder / f"{arm}-{i}.npy", allow_pickle=False)
            assert sha(rgb) == index[arm, i]
            for a in rgb:
                y = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
                # Strong chroma in the torso rectangle. Can include skin or background.
                r, g, b = a[320:, 128:336:2].astype(np.int16).transpose(2, 0, 1)
                chroma = np.sqrt(
                    (r - g).astype(float) ** 2 + (b - g).astype(float) ** 2
                )
                traces.append(
                    (
                        y[20:135, 390:490].mean(),
                        y[15:90, 10:85].mean(),
                        y.mean(),
                        100 * (chroma > 55).mean(),
                    )
                )
        v = np.asarray(traces)
        baseline = np.median(v[40:400], axis=0)
        shift = np.median(v.reshape(96, 40, 4), axis=1) - baseline
        for i, row in enumerate(shift):
            yield (arm, i, *row)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with (ROOT / "patches.csv").open("w", newline="") as h:
        writer = csv.writer(h)
        writer.writerow(["arm", "cycle", "wall", "lamp", "whole", "saturation_pp"])
        writer.writerows(summarize(ROOT.parent / sys.argv[1]))
