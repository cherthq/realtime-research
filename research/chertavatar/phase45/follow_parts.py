"""Partition a recent visual state, then fill missing pre-event split frames.

Post hoc hypothesis. Preserve the original RGB on every reproduced original.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from . import boundary
from .follow_color import SOUND, indexed, store, visual_only
from .horizon import audio


def manifest(path):
    return [json.loads(q) for q in path.read_text().splitlines()]


def separate(current, other, component):
    if (
        current.shape != other.shape
        or current.dtype != other.dtype
        or tuple(current.shape) != (1, 128, 4, 12, 16)
    ):
        raise ValueError("Mismatched visual history")
    x, y = current.float(), other.float()
    dx = (y - x).mean((-1, -2), keepdim=True)
    if component == "mean":
        v = x + dx
    elif component == "spatial":
        v = y - dx
    else:
        raise ValueError("Unknown component")
    return v.to(current.dtype)


def controls(base, who, study, x):
    old = Path(os.environ["OLD45"])
    tape = old / "gridtape04" if who == "call04" else study
    _, logs = indexed(tape if who == "call04" else old / "longc09", who, x)
    if who == "call09":
        for i, item in enumerate(manifest(study / "replay.jsonl")):
            if item["i"] != i or item["sha"] != logs[i]["sha"]:
                raise ValueError("Recreated tape differs")
            logs[i]["before"] = item["before"]
    proto = json.loads((study / "protocol.json").read_text())
    if not proto["early_controls"] or proto["portrait"] != who or proto["pcm"] != SOUND:
        raise ValueError("Expected early control")

    def restore(i):
        return boundary.restore(tape, i, base[4], logs[i])

    return restore, logs


def main():
    import fixed as f
    import torch

    from phase3 import thermal
    from phase4.deferred import install

    from .baseline import digest, engine, measure, pose, solver

    p = argparse.ArgumentParser()
    p.add_argument("study04")
    p.add_argument("study09")
    p.add_argument("--cool", type=float, default=0.27)
    p.add_argument("--fill", action="store_true")
    cfg = p.parse_args()
    x = audio(1407)
    if f.hasharr(x) != SOUND:
        raise ValueError("Wrong soundtrack")
    f.write("protocol.json", dict(pcm=SOUND, **vars(cfg)))
    ref = {"call04": cfg.study04, "call09": cfg.study09}
    before = thermal.sample()
    b = f.start()
    with torch.inference_mode(), solver(b, 4):
        warm, _, _ = pose(b, "call02", 127135)
        g = engine(b, (), 16, serial=True, preflight=True)
        install(g)
        g.defer_prefix = True
        measure(b, warm, x, 0, "fast", g)
        verify_count = 0
        arms = {}
        for who, source in ref.items():
            study = f.ROOT.parent / source
            prior = manifest(study / "decodes.jsonl")
            look = {(r["arm"], r["i"]): r for r in prior}
            h, _, _ = pose(b, who, 127135)
            state, logs = controls(h, who, study, x)
            for dest in [290, 304] if who == "call04" else [216]:
                donor = (dest - 2) % 25 + 2
                for short, left, right in [
                    ("healthy", dest, donor),
                    ("reverse", donor, dest),
                    ("sham", donor, donor + 25),
                ]:
                    name = f"{short}-{dest}"
                    rr = look[name, left]
                    if (rr["source"], rr["recipient"]) != (right, left):
                        raise ValueError("Mismatched historical pairing")
                    if not np.array_equal(
                        x[left * 32 * f.FS : (left * 32 + 39) * f.FS],
                        x[right * 32 * f.FS : (right * 32 + 39) * f.FS],
                    ):
                        raise ValueError("Mismatch in audio")
                    a, z = state(left), state(right)
                    full = visual_only(a, z)
                    _, y, _ = measure(b, full, x, left * 32, "fast", g)
                    if f.hasharr(y) != rr["sha"]:
                        raise ValueError("Prior transfer drift")
                    verify_count += 1
                    time.sleep(cfg.cool)
                    for comp in ["mean", "spatial"]:
                        label = f"{who}-{comp}-{name}"
                        val = separate(a[5][0], z[5][0], comp)
                        active = (*a[:5], (val, a[5][1]), a[6])
                        if [
                            i
                            for i, pair in enumerate(
                                zip(digest(a), digest(active), strict=True)
                            )
                            if pair[0] != pair[1]
                        ] != [6]:
                            raise ValueError("Wrong field changed")
                        print(label, flush=True)
                        peaks = []
                        for step in range(12):
                            i = left + step
                            active, y, _ = measure(b, active, x, 32 * i, "fast", g)
                            if not torch.equal(active[2], state(i + 1)[2]):
                                raise ValueError("Draw changed")
                            peaks.append(
                                store(
                                    label, i, y, recipient=left, source=right, step=step
                                )
                            )
                            time.sleep(cfg.cool)
                        thermal.verify(before, thermal.sample())
                        arms[label] = sum(v > 0.005 for v in peaks)
                        print("hits", arms[label], flush=True)
        f.write(
            "transfers.json",
            {
                "checked": verify_count,
                "arms": arms,
                "counters": thermal.verify(before, thermal.sample()),
            },
        )
        filled = {}
        if cfg.fill:
            for who, source in ref.items():
                h, _, _ = pose(b, who, 127135)
                state, logs = controls(h, who, f.ROOT.parent / source, x)
                label = who + "-missing"
                spans = [(52, 174), (186, 270)] if who == "call04" else [(52, 195)]
                filled[label] = spans
                for start, stop in spans:
                    active = state(start)
                    for i in range(start, stop):
                        active, y, _ = measure(b, active, x, i * 32, "fast", g)
                        if f.hasharr(y) != logs[i]["sha"] or digest(active) != digest(
                            state(i + 1)
                        ):
                            raise ValueError(
                                ("Missing interval reconstruction drift", who, i)
                            )
                        store(label, i, y)
                        if i % 25 == 0:
                            print("fill", who, i, flush=True)
                            thermal.verify(before, thermal.sample())
                        time.sleep(cfg.cool)
        f.write(
            "complete.json",
            {
                "filled": filled,
                "arms": arms,
                "counters": thermal.verify(before, thermal.sample()),
            },
        )


if __name__ == "__main__":
    main()
