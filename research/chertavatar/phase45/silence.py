"""Out-of-schedule transfer to the previously observed 64 s silence fault.

Reconstruct the old two-step joint renderer and verify it before intervening.
Use no prefix data from any affected block. The original trajectory crosses
the whole silence once. The variants run separately from the last reference
state before silence and feed back their own new video into the next block.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from .exposure import RULES, Guard
from .rescue import accepted, record


def track(raw):
    if raw.dtype != np.int16 or raw.shape != (160 * 1920,):
        raise ValueError("Need the original 6.4 s segment")
    x = np.pad(np.tile(raw, 96), (0, 7 * 1920))
    x[200 * 32 * 1920 : 250 * 32 * 1920] = 0
    return x


def reference(src, who, seed):
    cfg = json.loads((src / "protocol.json").read_text())
    if cfg["steps"] != 2 or [who, seed] not in cfg["runs"]:
        raise ValueError("Missing two-step reference")
    rows = [
        r
        for r in map(json.loads, (src / "blocks.jsonl").read_text().splitlines())
        if r["label"] == f"{who}-{seed}"
    ]
    if [r["i"] for r in rows] != list(range(480)):
        raise ValueError("Incomplete archive")
    return cfg["audio"], [r["sha"] for r in rows]


def main():
    import fixed as f
    import torch

    from phase3 import thermal

    from .baseline import engine, measure, pose, solver
    from .probe import observe, order

    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path, help="Archived a14rate run")
    p.add_argument("--who", default="call02")
    p.add_argument("--seed", type=int, default=170912)
    p.add_argument("--arms", nargs="+", choices=list(RULES), default=["plain"])
    p.add_argument("--mode", choices=("whole", "native"), default="whole")
    p.add_argument("--cool", type=float, default=0.27)
    p.add_argument("--save", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if len(set(a.arms)) != len(a.arms) or "plain" not in a.arms:
        raise ValueError("Need one control")
    expected, hashes = reference(a.reference, a.who, a.seed)
    x = track(np.fromfile(f.ASSETS / "drift.pcm", dtype="<i2", count=160 * f.FS))
    if f.hasharr(x) != expected:
        raise ValueError("Audio mismatch")
    b = f.start()
    start, end = (2, 6) if a.smoke else (200, 260)
    with torch.inference_mode(), solver(b, 2):
        h, _, _ = pose(b, "call02", a.seed)
        g = engine(b, width=32) if a.mode == "whole" else None
        measure(b, h, x, 0, a.mode, g)
        state, _, _ = pose(b, a.who, a.seed)
        anchor = order(state[5][0])
        temps = thermal.sample()
        ref = []
        arms = {}
        detectors = {k: Guard(anchor, k) for k in a.arms}
        acted = dict.fromkeys(a.arms, 0)
        last = dict.fromkeys(a.arms, None)
        rng = random.Random(20261217)
        for i in range(end):
            if i == start:
                arms = dict.fromkeys(a.arms, state)
                f.write(
                    "protocol.json",
                    {
                        "origin": float(np.median(ref)),
                        "source": "a14rate",
                        "mode": a.mode,
                        "portrait": a.who,
                        "seed": a.seed,
                        "ranges": [[start, end]],
                        "arms": a.arms,
                        "pcm": expected,
                        "evaluations": 2,
                        "smoke": a.smoke,
                    },
                )
            if i < start:
                state, y, _ = measure(b, state, x, i * 32, a.mode, g)
                if f.hasharr(y) != hashes[i]:
                    raise ValueError(("Archive mismatch", i))
                if i < 25:
                    ref.extend(y[:, 2::6, 2::6].mean((1, 2, 3)).tolist())
                time.sleep(a.cool)
            else:
                ranks = list(a.arms)
                rng.shuffle(ranks)
                renders = {}
                for k in ranks:
                    q = detectors[k]
                    q.reset(order(arms[k][5][0]))
                    with observe(False, q, evaluations=2):
                        arms[k], y, obs = measure(b, arms[k], x, i * 32, a.mode, g)
                    info = q.info()
                    acted[k] += info["actions"]
                    renders[k] = (f.hasharr(y), y, obs, info)
                    time.sleep(a.cool)
                for k, (sha, y, obs, info) in renders.items():
                    accepted(
                        hashes[i], k, i, arms[k], arms["plain"], sha, acted[k] == 0
                    )
                    last[k] = record(
                        f, k, start, i, y, last[k], obs, info, sha, hashes[i]
                    )
                    if a.save:
                        np.save(f.ROOT / f"{k}-{i}.npy", y, allow_pickle=False)
            if i % 20 == 0:
                thermal.verify(temps, thermal.sample())
                print(i, acted)
        thermal.verify(temps, thermal.sample())
        f.write(
            "complete.json", {"samples": (end - start) * len(a.arms), "verified": end}
        )


if __name__ == "__main__":
    main()
