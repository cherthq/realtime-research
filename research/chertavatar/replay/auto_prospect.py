"""Reproduce two archived controls and test prospectively on two further portraits."""

import json

import fixed as f
import numpy as np
import torch
from auto_long import anchored, template
from auto_watch import Watch
from phase1_control import setup, window
from phase1_fast import QuietBank
from phase1_pulse import make_masks, verify_fixed

# (portrait, seed, renderer, first quiet block, first resumed block)
RUNS = [
    ("call03", 170914, "joint", 10, 90),
    ("call04", 170915, "joint", 10, 90),
    ("call07", 170911, "outer", 200, 250),
    ("call02", 170912, "joint", 200, 250),
]


def archived(who, seed, mode):
    path = f.ROOT.parent / ("a14rate" if mode == "joint" else "a14guard")
    records = map(json.loads, (path / "blocks.jsonl").read_text().splitlines())
    expected = {
        r["i"]: r["sha"]
        for r in records
        if r.get("label") == f"{who}-{seed}" or r.get("arm") == mode
    }
    assert len(expected) == 480
    return expected


def advance(b, bank, obs, i, mode, hist, mask, refs, watches):
    rgb, new, _ = anchored(b, bank, obs, 32 * i, mode, hist, mask, True, refs)
    y = rgb[:, ::8, ::8].mean((1, 2)) @ np.array([0.299, 0.587, 0.114])
    quiet = not obs.any()
    return rgb, y, {arm: w.step(y, quiet, new, hist, arm) for arm, w in watches.items()}


def run(b, bank, who, seed, mode, start, resume):
    x, _ = template()
    known = start == 200
    if not known:
        x[start * 32 * f.FS : resume * 32 * f.FS] = 0
    expected = archived(who, seed, mode) if known else {}
    mask = make_masks(who, b.device)["mouth"].reshape(1, 1, 1, 12, 16)
    h = setup(b, {"who": who, "seed": seed})
    if mode != "joint" and not bank.cache:
        bank.prepare(b, h)
    refs = {}
    # Share the entire prefix. Branch permanently on an intervention, even
    # when the chosen history is numerically equal to the original.
    arms = ["control", "stable"] if known else ["control", "early", "stable"]
    groups = [(h, h[5][0], dict.fromkeys(arms, Watch()))]
    passes = 0
    for i in range(resume + 10):
        if i % 20 == 0:
            print(who, i, f.check_temp())
        obs = window(x, 32 * i)
        pending = []
        for state, hist, watches in groups:
            f.put(b, state)
            (rgb, y, choices), ms = f.timed(
                advance, b, bank, obs, i, mode, hist, mask, refs, watches
            )
            passes += 1
            new_state = f.take(b)
            if known and "control" in choices:
                assert f.hasharr(rgb if mode == "joint" else rgb[::4]) == expected[i], (
                    who,
                    i,
                )
            shared = {}
            digest = f.save(rgb) if i >= start - 1 else f.hasharr(rgb)
            for arm, (w, new, alarm) in choices.items():
                if alarm:
                    print("alert", who, arm, i)
                    pending.append((new_state, new, {arm: w}))
                else:
                    shared[arm] = w
                    common = new
                f.append(
                    "blocks.jsonl",
                    {
                        "who": who,
                        "i": i,
                        "arm": arm,
                        "alarm": alarm,
                        "quiet": not obs.any(),
                        "ms": ms,
                        "shared": len(choices),
                        "digest": digest,
                        "luma": y.tolist(),
                    },
                )
            if shared:
                pending.insert(0, (new_state, common, shared))
        groups = pending
        for state, _, _ in groups[1:]:
            verify_fixed(groups[0][0], state)
        assert sorted(a for _, _, g in groups for a in g) == sorted(arms)
    summary = {
        "who": who,
        "arms": arms,
        "passes": passes,
        "audio": f.hasharr(x),
        "checked": resume + 10 if known else 0,
        "portrait": f.sha(f.REPO / "realtime/demo-avatars" / (who + ".png")),
    }
    f.write(who + ".json", summary)
    return summary


@torch.inference_mode()
def main():
    f.write("protocol.json", {"runs": RUNS, "release": False, "steps": 2})
    b = f.start()
    with f.sampler(b, 2):
        bank = QuietBank(b)
        results = [run(b, bank, *case) for case in RUNS]
    f.write("complete.json", {"results": results, "release": False})


if __name__ == "__main__":
    main()
