"""Reposition each test recording on the model clock. Never move audio relative to its reference."""

import random
from dataclasses import replace
from unittest.mock import patch

import fixed as f
import numpy as np
import torch
from inputs import ASSETS, cases


def pcm(d):
    raw = np.fromfile(ASSETS / "continuous" / d["source"] / "recorded.pcm", dtype="<i2")
    return np.pad(raw, (d["offset"] * f.FS, 96 * f.FS))


def feed(x, t):
    return f.feed(x[t * f.FS : (t + 39) * f.FS], t, 32)


def shifted(row, shift):
    d = dict(row, offset=row["offset"] + shift, shift=shift)
    d["restart"] = round(row["pause"][1] * 25)
    d["block"] = (d["offset"] + d["restart"]) // 32 * 32
    assert d["block"] in (96, 128)
    return d


def record(d, arm, y, times, **extra):
    limit = d["restart"] + 27
    frames = y[d["offset"] : d["offset"] + limit].copy()
    assert len(frames) == limit
    f.append(
        "clips.jsonl",
        dict(
            key=d["key"],
            portrait=d["who"],
            seed=d["seed"],
            shift=d["shift"],
            offset=d["offset"],
            block=d["block"],
            cut=d["cut"],
            pause=d["pause"],
            stress=bool(d["warnings"]),
            method=arm,
            digest=f.save(frames),
            ms=times,
            **extra,
        ),
    )


def branch(b, d, x, cache):
    at = d["block"] - 32
    f.put(b, cache)
    before = [f.gen(b, feed(x, t)).frames for t in range(0, at, 32)]
    h = f.take(b)
    proof = d["shift"] == 0 and not d["warnings"]
    end = 224 if proof else ((d["restart"] + d["offset"] + 26) // 32 + 1) * 32
    states = []
    for arm in ["joint", "prior"] if d["shift"] % 2 == 0 else ["prior", "joint"]:
        f.put(b, h)
        frames = before.copy()
        times = []
        for t in range(at, end, 32):
            a = feed(x, t)
            if t == at and arm == "prior":
                cue = replace(b.listening.preview(a), profile="quiet")
                with patch.object(b.listening, "preview", lambda _, cue=cue: cue):
                    y, ms = f.timed(f.gen, b, a)
            else:
                y, ms = f.timed(f.gen, b, a)
            frames.append(y.frames)
            times.append(ms)
        result = np.concatenate(frames)
        if proof and arm == "joint":
            assert (
                f.hasharr(result[d["offset"] : d["offset"] + 152])
                == d["expected"]["rgb"]
            )
            assert f.hasharr(b.generator.get_state()) == d["expected"]["noise"]
        states.append(f.hasharr(b.generator.get_state()))
        record(d, arm, result, times, verified=proof and arm == "joint")
    assert states[0] == states[1]


@torch.inference_mode()
def main():
    rows = cases()
    core = [0, 8, 16, 24]
    # Run zero-shift controls first. Stress sources use the same coarse grid.
    grid = [(i, s) for s in core for i in range(2)]
    rest = [(i, s) for i in range(2) for s in range(32) if s not in core]
    rest += [(i, s) for i in range(2, 8) for s in core]
    random.Random(4021).shuffle(rest)
    grid += rest
    b = f.start()
    with f.sampler(b, 2):
        initial = {}
        for num, (i, s) in enumerate(grid):
            d = shifted(rows[i], s)
            if i not in initial:
                initial[i] = (f.fresh(b, d["who"], d["seed"]), b.reference)
            h, b.reference = initial[i]
            b.seed = d["seed"]
            branch(b, d, pcm(d), h)
            print(num + 1, d["key"], s, f.check_temp() if num % 8 == 0 else "")
    f.write("complete.json", {"pairs": len(grid), "release": False})


if __name__ == "__main__":
    main()
