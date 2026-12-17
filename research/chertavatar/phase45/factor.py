"""Paired intervention. Swap only the selected kind of context.

Use earlier boundaries at exactly the same point in the repeated audio.
The start of silence occurs one block after the discovery boundary.
Swap the *new* audio with another point, leaving the past untouched.
No compromised RGB or flag propagates from one branch into the next.
"""

import argparse
import itertools
import random
import time

import numpy as np

from .horizon import CYCLE
from .intervals import write


def cells(query, donors, shift):
    if (
        len(donors) != len(set(donors))
        or not donors
        or shift % CYCLE == 0
        or query + shift < 0
        or any(i < 0 or i >= query or (query - i) % CYCLE for i in donors)
    ):
        raise ValueError(
            "Need distinct same-phase earlier boundaries and different new audio"
        )
    # Do not rerun or count the three identical controls as independent trials.
    return sorted(
        {
            (ii, jj, kk)
            for donor in donors
            for ii, jj, kk in itertools.product(
                (query, donor), (query, donor), (query, query + shift)
            )
        }
    )


def exchange(h, noise):
    # Model position, chunk, audio left window, anchor and multimodal
    # history originate together. Replace only the random stream.
    return (*h[:2], noise[2], *h[3:])


def main():
    import fixed as f
    import torch

    from phase3 import thermal

    from .baseline import digest, measure, solver
    from .boundary import restore
    from .probe import order, reference, tools

    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("--query", type=int, default=107)
    p.add_argument("--donors", type=int, nargs="+", default=[32, 57, 82])
    p.add_argument("--replace", type=int, default=-5)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--cool", type=float, default=0.32)
    a = p.parse_args()
    if not 1 <= a.count <= 12:
        raise ValueError("Use a short replay")
    src = f.ROOT.parent / a.source
    cfg, x, log = reference(src)
    runs = cells(a.query, a.donors, a.replace)
    indices = [a.query, *a.donors]
    if max(a.query, a.query + a.replace) + a.count >= cfg["blocks"]:
        raise ValueError("Out of time range")
    random.Random(20261217).shuffle(runs)

    def span(t):
        return x[t * 32 * f.FS : ((t + a.count) * 32 + 7) * f.FS]

    if any(
        not np.array_equal(span(t), span(a.query)) for t in a.donors
    ) or np.array_equal(span(a.query + a.replace), span(a.query)):
        raise ValueError("Ineffective intervention")
    b = f.start()
    out = []
    with torch.inference_mode(), solver(b, 4):
        g, base = tools(b, cfg, x)
        states = {
            i: restore(src, i, base[4], log[i])
            for start in indices
            for i in range(start, start + a.count + 1)
        }
        # Unlike the video cues, the previous PCM should be phase matched.
        if any(not np.array_equal(states[t][3], states[a.query][3]) for t in a.donors):
            raise ValueError("Unmatched history of speech")
        if len({f.hasharr(states[t][2]) for t in indices}) != len(indices):
            raise ValueError("Cannot distinguish random streams")
        before = thermal.sample()
        for k, (h, r, s) in enumerate(runs):
            exact = h == r and s == a.query
            state = exchange(states[h], states[r])
            for j in range(a.count):
                state, y, obs = measure(b, state, x, (s + j) * 32, cfg["mode"], g)
                if not torch.equal(state[2], states[r + j + 1][2]):
                    raise RuntimeError("Consumed a different number of draws")
                sha = f.hasharr(y)
                if exact and (
                    sha != log[h + j]["sha"]
                    or digest(state) != digest(states[h + j + 1])
                ):
                    raise AssertionError(("Replay mismatch", h, r, s, j))
                light = y[:, 2::6, 2::6].mean(axis=(1, 2, 3))
                z = order(state[5][0])
                dc = (z - order(base[5][0]).mean(0)).mean(1).square().mean(-1).sqrt()
                out.append(
                    {
                        "history": h,
                        "noise": r,
                        "audio": s,
                        "block": j,
                        "control": int(exact),
                        "min": float(min(light)),
                        "mean": float(light.mean()),
                        "max": float(max(light)),
                        "low": int(
                            sum(
                                light
                                < 0.5 * np.median([v["light"] for v in log[:CYCLE]])
                            )
                        ),
                        "dc_peak": dc.max().item(),
                        "ms": obs["ms"],
                    }
                )
                time.sleep(a.cool)
            print(k + 1, len(runs), h, r, s)
            if k % 4 == 0:
                thermal.verify(before, thermal.sample())
        thermal.verify(before, thermal.sample())
    if sum(v["control"] for v in out) != len(indices) * a.count:
        raise AssertionError("Lost controls")
    write(f.ROOT / "factor.csv", out)
    f.write("complete.json", {**vars(a), "cells": len(runs), "rows": len(out)})


if __name__ == "__main__":
    main()
