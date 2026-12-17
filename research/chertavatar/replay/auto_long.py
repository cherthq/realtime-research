"""Replay a matched ten-minute exposure challenge, keeping one render per arm."""

import argparse
import json

import fixed as f
import numpy as np
import torch
from auto_anchor import SCALES, center
from auto_trial import separate, study
from phase1_fast import QuietBank, render, window
from phase1_pulse import make_masks, verify_fixed


def anchored(b, bank, obs, t, arm, history, mask, enabled, model):
    assert enabled
    if t == 0:
        model[arm] = b.previous[0].clone()
    with separate(b, history):
        out, w = render(b, bank, obs, t, "joint" if arm == "joint" else "bounded")
    new = b.previous[0]
    if arm in SCALES:
        new = center(new, model[arm], mask, arm)
    elif arm == "active" and (
        np.max(np.mean((obs[: 32 * f.FS].reshape(32, -1) / 32768.0) ** 2, axis=1))
        > 10**-4.6
    ):
        new = center(new, model[arm], mask, "outer")
    return out.frames, new, {"passes": 1, "weights": w}


def template():
    old = f.ROOT.parent / "two"
    meta = json.loads((old / "protocol.json").read_text())
    raw = np.fromfile(f.ASSETS / "drift.pcm", dtype="<i2", count=160 * f.FS)
    x = np.pad(np.tile(raw, 96), (0, 7 * f.FS))
    x[200 * 32 * f.FS : 250 * 32 * f.FS] = 0
    assert f.hasharr(x) == meta["audio"] and meta["steps"] == 2 and meta["n"] == 480
    return x, meta


@torch.inference_mode()
def main(arms, seed):
    x, meta = template()
    meta.update(arms=arms, seed=seed, release=False)
    assert meta["who"] == "call07"
    f.write("protocol.json", meta)
    n = meta["n"]
    b = f.start()
    with f.sampler(b, 2):
        h = f.fresh(b, "call07", seed)
        bank = QuietBank(b)
        bank.prepare(b, h)
        states = dict.fromkeys(arms, h)
        histories = dict.fromkeys(arms, h[5][0])
        refs = {}
        mask = make_masks("call07", b.device)["mouth"].reshape(1, 1, 1, 12, 16)
        checks = 0
        for i in range(n):
            if i % 20 == 0:
                print("block", i, f.check_temp(), flush=True)
            obs = window(x, i * 32)
            order = arms[i % len(arms) :] + arms[: i % len(arms)]
            digests = []
            for arm in order:
                f.put(b, states[arm])
                (frames, hist, info), ms = f.timed(
                    anchored,
                    b,
                    bank,
                    obs,
                    i * 32,
                    arm,
                    histories[arm],
                    mask,
                    True,
                    refs,
                )
                states[arm] = f.take(b)
                histories[arm] = hist
                sample = frames[::4].copy()
                digest = f.hasharr(sample)
                if arm != "joint":
                    digests.append(digest)
                if seed == 170910 and arm in ("bounded", "joint"):
                    src = (
                        f.ROOT.parent
                        / ("scale512" if arm == "bounded" else "two")
                        / f"b{i}.npy"
                    )
                    ref = np.load(src, allow_pickle=False)
                    assert np.array_equal(sample, ref[:: len(ref) // 8]), (i, arm)
                    checks += 1
                path = f.ROOT / f"{arm}-{i}.npy"
                np.save(path, sample, allow_pickle=False)
                f.append("blocks.jsonl", dict(arm=arm, i=i, ms=ms, sha=digest, **info))
            for arm in arms[1:]:
                verify_fixed(states[arms[0]], states[arm])
            if i == 0:
                assert len(set(digests)) == 1
        f.write(
            "complete.json",
            {
                "n": n,
                "arms": arms,
                "checked": checks,
                "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
                "release": False,
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=170910)
    p.add_argument(
        "--arms",
        nargs="+",
        default=["bounded", "global", "tile", "token"],
        choices=["joint", "bounded", "active", *SCALES],
    )
    p.add_argument("--panels", nargs="+")
    args = p.parse_args()
    if args.panels:
        study(args.panels, args.arms, {}, None, anchored)
    else:
        main(args.arms, args.seed)
