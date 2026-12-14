"""One quiet cell, four uncued successors, and matched restarts. Research only."""

import json
from unittest.mock import patch

import fixed as f
import numpy as np
import torch
from inputs import cases
from phase1_control import FACES, setup, window
from phase1_fast import QuietBank, policy
from phase1_sweep import pcm, record, shifted
from realtime.gpu import avatarforever as backend

ARMS = ("joint", "bounded", "video", "mouth")
SEEDS = (170910, 170911, 170912)


def make_masks(who, device):
    assert (f.WIDTH, f.HEIGHT) == (512, 384)
    x, y = FACES[who]
    idx = torch.arange(192, device=device)
    radius = 1.6 if who == "call02" else 1.1
    dist = (
        ((idx % 16 + 0.5 - x) / radius) ** 2 + ((idx // 16 + 0.5 - y) / 1.0) ** 2
    ).sqrt()
    mask = (2.0 - dist * 1.5).clamp(0.0, 1.0).reshape(1, 192, 1)
    return {"mouth": mask, "video": torch.ones_like(mask)}


def generate(b, bank, x, t, arm, masks):
    obs = window(x, t)
    a = f.feed(obs, t, 32)
    w = policy(obs, "bounded")
    if arm != "joint" and any(w) and b.listening.preview(a).profile != "quiet":
        with bank.install(w, video_mask=masks.get(arm)):
            return f.gen(b, a).frames, w
    return f.gen(b, a).frames, ()


def verify_fixed(ref, h):
    assert ref[:2] == h[:2] and torch.equal(ref[2], h[2])
    assert np.array_equal(ref[3], h[3]) and f.exact(ref[4], h[4])
    assert torch.equal(ref[5][1], h[5][1]) and ref[6] == h[6]


def restore_check(b, bank, x, t, masks, cued, original, states, frame_hashes, key):
    changed = cued[5][0]
    # Rebuild the cued first block's state with just the original video latent.
    f.put(b, cued)
    b.previous = (original.clone(), b.previous[1])
    undo, _ = generate(b, bank, x, t, "joint", masks)
    assert f.hasharr(undo) == frame_hashes["joint"]
    verify_fixed(states["joint"], f.take(b))
    assert f.exact(b.previous, states["joint"][5])

    # Keep the altered history in denoising, remove it only at the decoder.
    decode = backend.decode_video
    calls = []

    def splice(z, *args, **kwargs):
        calls.append(1)
        assert torch.equal(z[:, :, :4], changed)
        return decode(torch.cat([original, z[:, :, 4:]], 2), *args, **kwargs)

    f.put(b, cued)
    with patch.object(backend, "decode_video", splice):
        isolated, _ = generate(b, bank, x, t, "joint", masks)
    assert len(calls) == 1 and f.exact(b.previous, states["bounded"][5])
    verify_fixed(states["bounded"], f.take(b))
    f.append(
        "restore.jsonl",
        {
            "pair": key,
            "original": frame_hashes["joint"],
            "restored": f.hasharr(undo),
            "denoiser_only": f.save(isolated),
            "bounded": frame_hashes["bounded"],
        },
    )


def rollout(b, bank, x, who, seed, initial, masks, archive):
    key = f"{who}-{seed}"
    states = {}
    frame_hashes = {}
    for k in range(5):
        t = k * 32
        for arm in ARMS:
            f.put(b, initial if k == 0 else states[arm])
            (frames, w), ms = f.timed(
                generate, b, bank, x, t, arm if k == 0 else "joint", masks
            )
            assert tuple(w) == (
                (0.0, 0.0, 0.0, 0.25) if k == 0 and arm != "joint" else ()
            )
            h = f.take(b)
            if arm != "joint":
                verify_fixed(states["joint"], h)
            states[arm] = h
            digest = f.save(frames)
            frame_hashes[arm] = digest
            if who == "call07" and seed == 170910 and arm in ("joint", "bounded"):
                assert f.hasharr(frames[::4]) == archive[(arm, k)]
            diff = h[5][0].float() - states["joint"][5][0].float()
            f.append(
                "pulses.jsonl",
                {
                    "pair": key,
                    "i": k,
                    "arm": arm,
                    "ms": ms,
                    "digest": digest,
                    "latent_rms": diff.square().mean().sqrt().item(),
                    "cue": w,
                },
            )
        if k == 0:
            cued = states["bounded"]
            original = states["joint"][5][0]
            changed = states["bounded"][5][0]
            assert not torch.equal(original, changed)
        if k == 1:
            restore_check(
                b, bank, x, t, masks, cued, original, states, frame_hashes, key
            )
    print("verified pulse", key, f.check_temp())


def restarts(b, bank, row, h, masks, prior):
    for shift in (0, 6, 16, 24):
        d = shifted(row, shift)
        x = pcm(d)
        for arm in ARMS:
            f.put(b, h)
            frames = []
            actions = []
            times = []
            for t in range(0, d["offset"] + d["restart"] + 27, 32):
                (y, w), ms = f.timed(generate, b, bank, x, t, arm, masks)
                frames.append(y)
                actions.append(w)
                times.append(ms)
            rgb = np.concatenate(frames)
            if arm in ("joint", "bounded"):
                v = rgb[d["offset"] : d["offset"] + d["restart"] + 27]
                assert f.hasharr(v) == prior[(row["who"], shift, arm)]
            record(d, arm, rgb, times, actions=actions, panel="pulse")
        print("restart", row["who"], shift, f.check_temp())


def main():
    src = f.ROOT.parent / "scale512"

    def rows(name):
        return map(json.loads, (src / name).read_text().splitlines())

    archive = {(r["arm"], r["i"]): r["sha"] for r in rows("blocks.jsonl") if r["i"] < 5}
    prior = {
        (r["portrait"], r["shift"], r["method"]): r["digest"]
        for r in rows("clips.jsonl")
    }
    assert len(archive) == 10 and len(prior) == 16
    raw = np.fromfile(f.ASSETS / "drift.pcm", dtype="<i2", count=160 * f.FS)
    x = np.tile(raw, 2)[: 167 * f.FS]
    f.write(
        "protocol.json",
        {
            "seeds": SEEDS,
            "arms": ARMS,
            "audio": f.hasharr(x),
            "steps": 2,
            "blocks": 5,
            "shifts": [0, 6, 16, 24],
        },
    )
    b = f.start()
    with f.sampler(b, 2):
        bank = QuietBank(b)
        for idx, row in enumerate(cases()[:2]):
            who = row["who"]
            masks = make_masks(who, b.device)
            for seed in SEEDS:
                h = setup(b, dict(row, seed=seed))
                if idx == 0 and seed == SEEDS[0]:
                    bank.prepare(b, h)
                rollout(b, bank, x, who, seed, h, masks, archive)
        for row in cases()[:2]:
            restarts(
                b, bank, row, setup(b, row), make_masks(row["who"], b.device), prior
            )
    f.write("complete.json", {"pairs": 6, "clips": 32, "release": False})


if __name__ == "__main__":
    with torch.inference_mode():
        main()
