"""Confirm visual measurement sensitivity with paired raw and corrected frames."""

import argparse
import sys
import time

import fixed as f
import numpy as np
import torch
from inputs import cases
from phase1_control import setup, window
from phase1_fast import QuietBank, render
from phase1_pulse import verify_fixed
from phase1_sweep import pcm, record, shifted


def scenarios(rows):
    for i, row in enumerate(rows):
        if i < 2:
            for s in range(0, 32, 2):
                yield "seed", dict(shifted(row, s), seed=632109 + i)
        else:
            for s in range(0, 32, 8):
                yield "stress", shifted(row, s)
    for j, who in enumerate(("call03", "call04")):
        for s in range(0, 32, 4):
            yield "portrait", dict(shifted(rows[0], s), who=who, seed=632117 + j)


@torch.inference_mode()
def main(cv_path):
    if cv_path:
        sys.path.append(cv_path)
    import cv2
    from auto_display import Stabilizer

    cv2.setNumThreads(1)
    arms = ["joint", "bounded"]
    methods = arms + [arm + "-" + v for arm in arms for v in ("simple", "smooth")]
    f.write("protocol.json", {"arms": methods, "render": arms, "release": False})
    b = f.start()
    n = 0
    with f.sampler(b, 2):
        bank = QuietBank(b)
        last = None
        for panel, d in scenarios(cases()):
            current = d["who"], d["seed"]
            if last != current:
                h = setup(b, d)
                last = current
            if not bank.cache:
                bank.prepare(b, h)
            x = pcm(d)
            states = []
            for arm in arms[:: 1 if n % 2 == 0 else -1]:
                f.put(b, h)
                variants = {
                    arm + "-simple": Stabilizer(),
                    arm + "-smooth": Stabilizer(smooth=True),
                }
                rgb = {k: [] for k in (arm, *variants)}
                times = {k: [] for k in rgb}
                for t in range(0, d["offset"] + d["restart"] + 27, 32):
                    (y, _), ms = f.timed(render, b, bank, window(x, t), t, arm)
                    digest = f.hasharr(y.frames)
                    rgb[arm].append(y.frames)
                    times[arm].append(ms)
                    for label, fn in variants.items():
                        start = time.perf_counter()
                        # Intervening dropped frames are held unchanged, never submitted
                        # to either display processor. Analyze the capped columns.
                        adjusted = np.stack(
                            [
                                frame
                                if (89 + t + j) % 25 == 24
                                else fn(frame, 0.08 if (89 + t + j) % 25 == 0 else 0.04)
                                for j, frame in enumerate(y.frames)
                            ]
                        )
                        elapsed = 1000 * (time.perf_counter() - start)
                        rgb[label].append(adjusted)
                        times[label].append(ms + elapsed)
                    assert digest == f.hasharr(y.frames)
                    f.append(
                        "blocks.jsonl",
                        {
                            "n": n,
                            "arm": arm,
                            "ms": ms,
                            "passes": 1,
                            "t": t,
                            "sha": digest,
                        },
                    )
                states.append(f.take(b))
                for label, frames in rgb.items():
                    record(d, label, np.concatenate(frames), times[label], panel=panel)
            verify_fixed(*states)
            n += 1
            print(n, panel, d["who"], d["shift"], f.check_temp(), flush=True)
    f.write(
        "complete.json",
        {
            "clips": n * len(methods),
            "renders": n * len(arms),
            "pulses": 0,
            "release": False,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cv-path")
    main(**vars(p.parse_args()))
