"""Paired CPU-only screen, recording every fourth native tick from archived tracks."""

import csv
import json
import time

import cv2
import numpy as np
from auto_display import Stabilizer
from inputs import ROOT


def frames(folder, arm):
    import score

    if arm:
        index = {
            r["i"]: r["sha"]
            for r in map(json.loads, (folder / "blocks.jsonl").read_text().splitlines())
            if r["arm"] == arm
        }
    for i in range(480):
        path = folder / (f"{arm}-{i}.npy" if arm else f"b{i}.npy")
        x = np.load(path, allow_pickle=False)
        if arm:
            assert score.sha(x) == index[i]
        yield from x[:: len(x) // 8]


def metrics(im):
    y = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    r, g, b = im[328:365, 305:340].mean((0, 1))
    return [y.mean(), y[20:135, 390:490].mean(), y[15:90, 10:85].mean(), r - g, b - g]


def evaluate(src, arm, label, writer):
    state = Stabilizer()
    pairs = []
    for k, x in enumerate(frames(src, arm)):
        start = time.perf_counter()
        y = state(x, 0.16)
        ms = 1000 * (time.perf_counter() - start)
        writer.writerow(
            [label, k, state.level, int(state.extreme), ms, *metrics(x), *metrics(y)]
        )
        if k in (100, 40 * 43 + 20, 40 * 61 + 20, 40 * 89 + 20):
            pairs.append(np.vstack([x, y]))
    assert k == 3839
    cv2.imwrite(str(ROOT / (label + ".jpg")), np.hstack(pairs)[:, :, ::-1])
    print(label, state.ref, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with (ROOT / "screen.csv").open("w", newline="") as file:
        w = csv.writer(file)
        fields = ["mean", "wall", "lamp", "r", "b"]
        w.writerow(
            [
                "label",
                "k",
                "level",
                "extreme",
                "ms",
                *fields,
                *["post_" + k for k in fields],
            ]
        )
        for name, arm, label in [
            ("two", None, "joint0"),
            ("a14drift", "bounded", "bounded0"),
            ("a14repeat", "joint", "joint1"),
            ("a14repeat", "bounded", "bounded1"),
            ("a14guard", "outer", "stress"),
        ]:
            evaluate(ROOT.parent / name, arm, label, w)
    (ROOT / "complete.json").write_text(json.dumps({"pairs": 19200, "hz": 6.25}))
