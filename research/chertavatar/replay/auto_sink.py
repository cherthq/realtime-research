"""Decompose the warm-up effect with a matched RNG for the entire continuation."""

import json

import fixed as f
import numpy as np
import torch
from auto_noise import SEEDS, SHIFTS
from inputs import cases
from phase1_control import setup, window
from phase1_fast import QuietBank, render
from phase1_pulse import verify_fixed
from phase1_sweep import pcm, record, shifted

ARMS = ("joint", "bounded", "sink", "recent", "both", "average")


def swap(initial, other, arm):
    assert f.exact((initial[4][1], initial[5][1]), (other[4][1], other[5][1]))
    assert initial[6] == other[6] and np.array_equal(initial[3], other[3])
    a, b = initial[4][0], initial[5][0]
    if arm in ("sink", "both"):
        a = other[4][0]
    if arm in ("recent", "both"):
        b = other[5][0]
    if arm == "average":
        # Preserve the actual reference cell and average the remaining three.
        z = a[:, :, 1:].float().mean(2, keepdim=True).to(a.dtype)
        a = torch.cat((a[:, :, :1], z.expand_as(a[:, :, 1:])), dim=2)
    return (*initial[:4], (a, initial[4][1]), (b, initial[5][1]), initial[6])


def lookup():
    matched = {}
    for name in ("a14cross", "a14env", "a14noise"):
        rows = map(
            json.loads, (f.ROOT.parent / name / "clips.jsonl").read_text().splitlines()
        )
        for r in rows:
            label = r["method"]
            if (
                label.startswith("mix")
                and len(set(r["bits"][1:])) == 1
                and r["bits"][0] != r["bits"][1]
            ):
                matched[(r["portrait"], SEEDS[r["bits"][1]], r["shift"], "both")] = r[
                    "digest"
                ]
            if label in ("joint", "bounded"):
                matched[(r["portrait"], r["seed"], r["shift"], label)] = r["digest"]
    return matched


@torch.inference_mode()
def main():
    archive = lookup()
    f.write(
        "protocol.json",
        {"arms": ARMS, "seeds": SEEDS, "shifts": SHIFTS, "release": False},
    )
    b = f.start()
    verified = n = 0
    with f.sampler(b, 2):
        bank = QuietBank(b)
        for row in cases()[:2]:
            states = [setup(b, dict(row, seed=s)) for s in SEEDS]
            if not bank.cache:
                bank.prepare(b, states[0])
            for idx, seed in enumerate(SEEDS):
                b.seed = seed
                initial = {arm: swap(states[idx], states[1 - idx], arm) for arm in ARMS}
                for shift in SHIFTS:
                    d = dict(shifted(row, shift), seed=seed)
                    x = pcm(d)
                    order = ARMS[n % len(ARMS) :] + ARMS[: n % len(ARMS)]
                    check = None
                    for arm in order:
                        f.put(b, initial[arm])
                        images = []
                        times = []
                        for t in range(0, d["offset"] + d["restart"] + 27, 32):
                            (v, w), ms = f.timed(
                                render,
                                b,
                                bank,
                                window(x, t),
                                t,
                                "joint" if arm == "joint" else "bounded",
                            )
                            images.append(v.frames)
                            times.append(ms)
                            f.append(
                                "blocks.jsonl",
                                {
                                    "arm": arm,
                                    "passes": 1,
                                    "ms": ms,
                                    "t": t,
                                    "n": n,
                                    "weights": w,
                                },
                            )
                        current = f.take(b)
                        if check is None:
                            check = current
                        else:
                            verify_fixed(check, current[:4] + (check[4],) + current[5:])
                        y = np.concatenate(images)
                        if arm in ("joint", "bounded", "both"):
                            key = d["who"], seed, shift, arm
                            assert (
                                f.hasharr(
                                    y[d["offset"] : d["offset"] + d["restart"] + 27]
                                )
                                == archive[key]
                            ), key
                            verified += 1
                        record(d, arm, y, times, panel="sink")
                    n += 1
                    print(
                        n, row["who"], seed, shift, verified, f.check_temp(), flush=True
                    )
    f.write(
        "complete.json",
        {"clips": n * len(ARMS), "checked": verified, "pulses": 0, "release": False},
    )


if __name__ == "__main__":
    main()
