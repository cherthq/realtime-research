"""Offline long-silence failure replay. Never regenerate or rewrite a displayed block."""

import json
from contextlib import nullcontext
from unittest.mock import patch

import fixed as f
import numpy as np
import torch
from auto_long import anchored, template
from phase1_control import setup, window
from phase1_fast import QuietBank
from phase1_pulse import make_masks, verify_fixed
from realtime.gpu import avatarforever as backend

ARMS = ("control", "last", "half", "warm", "flip", "early")


def opposite():
    original = backend.noise_video_state

    def changed(*args, **kwargs):
        v, tools = original(*args, **kwargs)
        assert v.latent.shape[1] == 2304, v.latent.shape
        v.latent[:, -768:, :128].neg_()
        return v, tools

    return patch.object(backend, "noise_video_state", changed)


def render(b, bank, obs, i, mode, hist, mask, refs, arm, flip):
    with opposite() if flip else nullcontext():
        rgb, next_hist, _ = anchored(b, bank, obs, 32 * i, mode, hist, mask, True, refs)
    y = rgb[:, ::8, ::8].mean((1, 2)) @ np.array([0.299, 0.587, 0.114])
    # Detect an incipient fade in the already received block using its own
    # beginning and end. Only activate on silent conditioning.
    tail = 2 if arm == "early" else 4
    alarm = bool(not obs.any() and y[:4].mean() - y[-tail:].mean() > 5.0)
    if alarm:
        if arm in ("last", "early"):
            next_hist = hist
        elif arm == "half":
            next_hist = torch.lerp(next_hist.float(), hist.float(), 0.5).to(hist.dtype)
        elif arm == "warm":
            next_hist = refs[mode]
    return rgb, next_hist, y, alarm


def run(b, bank, x, who, seed, mode, mask):
    h = setup(b, {"who": who, "seed": seed})
    if not bank.cache:
        bank.prepare(b, h)
    refs = {}
    states = {"control": (h, h[5][0], False)}
    src = f.ROOT.parent / ("a14rate" if mode == "joint" else "a14guard")
    expected = {
        r["i"]: r["sha"]
        for r in map(json.loads, (src / "blocks.jsonl").read_text().splitlines())
        if r.get("label") == f"{who}-{seed}" or r.get("arm") == mode
    }
    assert len(expected) == 480
    for i in range(260):
        if i % 20 == 0:
            print(who, i, f.check_temp(), flush=True)
        if i == 200:
            states = dict.fromkeys(ARMS, states["control"])
        obs = window(x, 32 * i)
        for arm, (state, hist, flip) in list(states.items()):
            f.put(b, state)
            (rgb, next_hist, y, alarm), ms = f.timed(
                render, b, bank, obs, i, mode, hist, mask, refs, arm, flip
            )
            if arm == "control":
                assert f.hasharr(rgb if mode == "joint" else rgb[::4]) == expected[i], (
                    who,
                    i,
                )
            states[arm] = (f.take(b), next_hist, alarm and arm == "flip")
            verify_fixed(states["control"][0], states[arm][0])
            if i >= 200:
                digest = f.save(rgb)
                f.append(
                    "blocks.jsonl",
                    {
                        "who": who,
                        "mode": mode,
                        "i": i,
                        "arm": arm,
                        "passes": 1,
                        "ms": ms,
                        "alarm": alarm,
                        "luma": y.tolist(),
                        "digest": digest,
                    },
                )
    print(who, "checked", 260, flush=True)


@torch.inference_mode()
def main():
    x, meta = template()
    f.write("protocol.json", {"arms": ARMS, "audio": meta["audio"], "release": False})
    b = f.start()
    with f.sampler(b, 2):
        bank = QuietBank(b)
        for who, seed, mode in [
            ("call02", 170912, "joint"),
            ("call07", 170911, "outer"),
        ]:
            mask = make_masks(who, b.device)["mouth"].reshape(1, 1, 1, 12, 16)
            run(b, bank, x, who, seed, mode, mask)
    f.write(
        "complete.json",
        {"verified": 520, "branches": 120 * len(ARMS), "release": False},
    )


if __name__ == "__main__":
    main()
