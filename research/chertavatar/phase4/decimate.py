"""Screen possible idle-only edits on decoded pictures before publication.

The selector sees only sixteen available luma frames. Evaluation independently
visits the previous and next displayed frames. A test covers exactly one
hypothetical edit; it never speeds up already shortened media.
"""

import argparse
import json
import time
from itertools import pairwise, product

import numpy as np

from .idle_clock import choose, visible

JOBS = ("quiet10", "restseed")
METHODS = ("whole", "even", "calm", "shown")
OFFSET = 89
INTERVALS = tuple(range(256, 384, 16))
DROPS = tuple(product(range(3, 7), range(9, 13)))


def shown(phase, drops=None, *, adjacent=False):
    ids = tuple(range(16)) if not drops else visible(drops)
    keep = tuple(k for n, k in enumerate(ids) if (phase + n) % 25 != 24)
    if adjacent:
        left = -2 if phase % 25 == 0 else -1
        right = 17 if (phase + len(ids)) % 25 == 24 else 16
        return (left, *keep, right)
    return keep


def select(phase, cost):
    """The read-only cost oracle is indexed within [0,15] throughout."""

    def peak(pair):
        ix = shown(phase, pair)
        return np.max([cost(i, j)[:2] for i, j in pairwise(ix)], axis=0)

    if any((phase + i) % 25 == 24 for i in (13, 14, 15, 16)):
        return None
    base = peak(None)
    # A constant region must remain constant. Avoid division by zero.
    norm = np.maximum(base, 1e-9)
    options = []
    for pair in DROPS:
        ratios = peak(pair) / norm
        options.append(
            (max(ratios), sum(ratios), abs(pair[0] - 4) + abs(pair[1] - 11), pair)
        )
    best = min(options)
    return best[-1] if best[0] <= 1.05 else None


def pick(luma, phase):
    import cv2

    if luma.shape != (16, 384, 512) or luma.dtype != np.uint8:
        raise ValueError("Require the complete decoded luma interval")
    memo = {}

    def cost(i, j):
        if (i, j) not in memo:
            diff = cv2.absdiff(luma[i], luma[j])
            memo[i, j] = (cv2.mean(diff)[0], cv2.mean(diff[48:252, 148:364])[0])
        return memo[i, j]

    return select(phase, cost)


def measure(frames, phase, drops):
    """Include the incoming and outgoing joins for every comparison."""
    if frames.shape != (20, 384, 512):
        raise ValueError("Missing neighboring frames")
    ix = np.asarray(shown(phase, drops, adjacent=True)) + 2
    delta = np.abs(np.diff(frames[ix].astype(np.int16), axis=0))
    row = {
        "steps": len(delta),
        "omit": 0 if drops is None else 2,
        "first_drop": 0 if drops is None else drops[0],
        "second_drop": 0 if drops is None else drops[1],
    }
    for region, x in (
        ("whole", delta),
        ("face", delta[:, 48:252, 148:364]),
        ("lower", delta[:, 280:, 56:456]),
    ):
        changes = x.mean((1, 2))
        row[region] = float(changes.max())
        row[region + "_path"] = float(changes.sum())
    return row


def run():
    import cv2
    import score
    from inputs import ROOT

    from phase3.waveform import FS, waveform

    from .color_watch import read
    from .face_score import load_pair
    from .trajectory import roster

    cv2.setNumThreads(1)
    count = 0
    for job in JOBS:
        src = ROOT.parent / job
        people, n, seed = roster(job)
        x = waveform(n)
        protocol = json.loads((src / "protocol.json").read_text())
        idx = read(src / "blocks.jsonl", ("portrait", "method", "i"))
        if (
            protocol["seed"] != seed
            or protocol["pcm"] != score.sha(x)
            or n != 24
            or x[256 * FS : 384 * FS].any()
        ):
            raise ValueError("Not the planned silent interval")
        for who in people:
            pairs = [
                load_pair(src, who, idx, i, ("fixed",))[0] for i in range(6, 14, 2)
            ]
            rgb, decoded = (
                np.concatenate([p[view, "fixed"] for p in pairs])
                for view in ("rgb", "coded")
            )
            gray = np.stack([cv2.cvtColor(y, cv2.COLOR_RGB2GRAY) for y in decoded])
            for tick in INTERVALS:
                start = tick - 6 * 32
                phase = OFFSET + tick
                local = gray[start : start + 16]
                # Inputs to pick have no view onto either adjacent interval.
                local = local.copy()
                begin = time.perf_counter()
                decision = pick(local, phase)
                elapsed = (time.perf_counter() - begin) * 1000
                for arm, drops in zip(
                    METHODS,
                    (None, (4, 11), choose(rgb[start : start + 16], "calm7"), decision),
                    strict=True,
                ):
                    stats = measure(gray[start - 2 : start + 18], phase, drops)
                    score.append(
                        "steps.jsonl",
                        dict(
                            job=job,
                            key=who,
                            method=arm,
                            tick=tick,
                            clear=not x[(tick + 16) * FS : (tick + 23) * FS].any(),
                            ms=elapsed if arm == "shown" else 0.0,
                            **stats,
                        ),
                    )
                    count += 1
            print(job, who, count, flush=True)
    (ROOT / "complete.json").write_text(json.dumps({"rows": count}))


if __name__ == "__main__":
    argparse.ArgumentParser().parse_args()
    run()
