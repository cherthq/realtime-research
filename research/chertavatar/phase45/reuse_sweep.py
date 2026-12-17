"""Rank cross-sigma candidates on matched non-recursive and recursive trials.

Keep process warm-up outside the measured interval. Build and release one
graph family at a time. Every new candidate starts from the control's images
and generator state for matched starts. A separate branch follows itself.
"""

import argparse
import gc
import time
import weakref

import fixed as f
import numpy as np
import torch

from phase3 import thermal
from phase3.rollout import open_portrait, waveform

from .baseline import digest, engine, measure
from .sound import SoundReuse

DEFAULT = ["plain", "capture", "initial", "alternating", "middle", "late", "first"]


def variant(b, name):
    if name == "plain":
        return None
    code, *span = name.split("-")
    lo, hi = map(int, span) if span else (0, 48)
    return SoundReuse(code, hi, lo)


def start(b, name):
    gc.collect()
    torch.cuda.empty_cache()
    return engine(b, ["av_rows"], 32, serial=True, sound=variant(b, name))


def compare(x, a):
    d = (x.astype(np.float32) - a.astype(np.float32)) / 255.0
    mae = float(np.mean(abs(d)))
    return {
        "mae": mae,
        "rmse": float(np.sqrt(np.mean(d * d))),
        "spike": float(abs(d).max()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", default=DEFAULT)
    p.add_argument("--blocks", type=int, default=12)
    p.add_argument("--portraits", default="call02,call07")
    p.add_argument("--seed", type=int, default=20261217)
    p.add_argument("--cool", type=float, default=0.14)
    p.add_argument("--reference", default="whole02")
    a = p.parse_args()
    if a.arms[0] != "plain" or len(set(a.arms)) != len(a.arms):
        raise ValueError("Control required first")
    x = waveform(a.blocks)
    f.write("protocol.json", dict(**vars(a), pcm=f.hasharr(x)))
    b = f.start()
    others = {}
    count = 0
    with torch.inference_mode(), f.sampler(b, 4):
        open_portrait(b, "call02", a.seed)
        starts = {}
        xy = {}
        for who in a.portraits.split(","):
            h, initial = open_portrait(
                b, who, a.seed + int(who[-2:]) - 1, include_heldout=True
            )
            starts[who] = h, b.reference
            xy[who] = f.hasharr(initial)
        f.write("initial.json", xy)
        for k, arm in enumerate(a.arms):
            who = next(iter(starts))
            h, b.reference = starts[who]
            f.put(b, h)
            began = time.perf_counter()
            g = start(b, arm)
            measure(b, h, x, 0, "whole", g)
            warmup = time.perf_counter() - began
            before = thermal.sample()
            torch.cuda.reset_peak_memory_stats()
            print(arm, "compiled", round(warmup, 2))
            costs = []
            deltas = []
            cross = []
            for who in a.portraits.split(","):
                state, b.reference = starts[who]
                for i in range(a.blocks):
                    key = (who, i)
                    if arm == "plain":
                        others[key] = state
                    prev = others[key]
                    same = None
                    if i > 0 and arm not in ("plain", "capture"):
                        _, same, _ = measure(b, prev, x, i * 32, "whole", g)
                    state, y, stats = measure(b, state, x, i * 32, "whole", g)
                    test = f.ROOT.parent / a.reference / f"{who}-whole-{i}.npy"
                    ref = np.load(test, allow_pickle=False)
                    rgb = f.hasharr(y)
                    if arm in ("plain", "capture") and not np.array_equal(y, ref):
                        raise ValueError(("Different control", who, i))
                    d = compare(y, ref)
                    m = compare(same if same is not None else y, ref)
                    f.append(
                        "blocks.jsonl",
                        dict(
                            portrait=who,
                            i=i,
                            method=arm,
                            sha=rgb,
                            state=digest(state),
                            direct=m["mae"],
                            **d,
                            **stats,
                        ),
                    )
                    costs.append(stats["ms"])
                    deltas.append(d["mae"])
                    cross.append(m["mae"])
                    if arm not in ("plain", "capture"):
                        np.save(f.ROOT / f"{who}-{arm}-{i}.npy", y, allow_pickle=False)
                    count += 1
                    if a.cool:
                        time.sleep(a.cool * (2 if same is not None else 1))
                    if i % 5 == 0:
                        thermal.verify(before, thermal.sample())
            thermal.verify(before, thermal.sample())
            s = {
                "method": arm,
                "blocks": len(costs),
                "p50": float(np.median(costs)),
                "p95": float(np.percentile(costs, 95)),
                "max": float(max(costs)),
                "mae": float(np.mean(deltas)),
                "direct": float(np.mean(cross)),
                "warmup": warmup,
                "peak": torch.cuda.max_memory_allocated(),
                "reserved": torch.cuda.max_memory_reserved(),
                "replay": g.replays,
            }
            print(s)
            f.append("candidates.jsonl", s)
            seen = weakref.ref(g)
            del g
            gc.collect()
            if seen() is not None:
                raise RuntimeError("Graph survived its trial")
        f.write("complete.json", {"arms": a.arms, "samples": count})


if __name__ == "__main__":
    main()
