"""Paired synthetic prompts for a frozen two-step renderer. No recorded targets."""

import argparse
from unittest.mock import patch

import fixed as f
import numpy as np
import torch
from phase1_control import setup, window
from phase1_fast import QuietBank, policy
from phase1_pulse import verify_fixed
from realtime.gpu import avatarforever as backend


def signal(seed, blocks):
    # Entirely procedural harmonic and noisy bursts. Sample timing, not human phonemes.
    rng = np.random.default_rng(seed)
    quiet = np.zeros(blocks * 32 + 7, dtype=bool)
    for t in range(0, blocks * 32, 32):
        first, last = [
            (0, 8),
            (0, 16),
            (0, 24),
            (8, 16),
            (8, 24),
            (16, 24),
            (16, 32),
            (24, 32),
            (8, 32),
            (0, 32),
            (0, 0),
        ][
            int(
                rng.choice(
                    11,
                    p=[0.1, 0.1, 0.09, 0.08, 0.09, 0.09, 0.11, 0.13, 0.07, 0.06, 0.08],
                )
            )
        ]
        if last:
            p = max(0, t + first - int(rng.integers(0, 5)))
            q = min(len(quiet), t + last + int(rng.integers(0, 5)))
            quiet[p:q] = True
    n = len(quiet) * f.FS
    time = np.arange(n) / 48000
    knots = np.linspace(0, n, blocks * 9)
    pitch = np.interp(np.arange(n), knots, rng.uniform(90, 265, len(knots)))
    phase = np.cumsum(2 * np.pi * pitch / 48000)
    tone = sum(np.sin(phase * i) / i for i in range(1, 8))
    amp = 0.09 * (0.58 + 0.42 * np.sin(time * 23)) + 0.03
    samples = (amp * tone + 0.025 * rng.normal(size=n)).reshape(-1, f.FS)
    samples[quiet] = 0
    return np.rint(np.clip(samples.ravel(), -1, 1) * 32767).astype("<i2")


def observe(b, a):
    # The first clean prediction is already available in the two-step renderer.
    values = []
    step = backend.EulerDiffusionStep.step

    def capture(obj, latent, prediction, *args, **kwargs):
        values.append(prediction[:, -768:, :128].detach().clone())
        return step(obj, latent, prediction, *args, **kwargs)

    with patch.object(backend.EulerDiffusionStep, "step", capture):
        frames = f.gen(b, a).frames
    assert len(values) == 2
    v = b.previous[0]
    assert v.shape == (1, 128, 4, 12, 16), v.shape
    coarse = values[0].reshape(1, 4, 12, 16, 128).permute(0, 4, 1, 2, 3).to(v.dtype)
    return frames, coarse


def collect(b, bank, idx, blocks):
    split = "fit" if idx < 24 else ("val" if idx < 28 else "audit")
    who = (("call03", "call04") if split != "audit" else ("call07", "call02"))[idx % 2]
    seed = 613000 + idx
    h = setup(b, {"who": who, "seed": seed})
    if not bank.cache:
        bank.prepare(b, h)
    x = signal(seed, blocks)
    data = []
    for i in range(blocks):
        t = i * 32
        obs = window(x, t)
        a = f.feed(obs, t, 32)
        w = policy(obs, "bounded")
        if not any(w) or b.listening.preview(a).profile == "quiet":
            f.gen(b, a)
            continue
        old = f.take(b)
        f.gen(b, a)
        ref = f.take(b)
        f.put(b, old)
        with bank.install(w):
            _, coarse = observe(b, a)
        now = f.take(b)
        verify_fixed(ref, now)
        seen = now[5][0]
        target = ref[5][0]
        if not data:
            print(
                "first",
                idx,
                i,
                w,
                seen.shape,
                seen.dtype,
                float((target.float() - seen.float()).square().mean().sqrt()),
                flush=True,
            )
        sample = torch.cat(
            [
                v.cpu().to(torch.bfloat16)
                for v in (seen, old[5][0], old[4][0], coarse, target)
            ]
        )
        assert torch.isfinite(sample).all()
        data.append((i, w, sample))
        # Diversify incoming histories without consulting evaluation data.
        if (idx + i) % 3 == 0:
            f.put(b, ref)
    assert len(data) > 0
    file = f.ROOT / f"pairs-{idx:02}.pt"
    torch.save(
        {
            "v": torch.stack([r[2] for r in data]),
            "w": torch.tensor([r[1] for r in data]),
            "i": torch.tensor([r[0] for r in data]),
        },
        file,
    )
    f.append(
        "manifest.jsonl",
        {
            "idx": idx,
            "split": split,
            "who": who,
            "seed": seed,
            "blocks": blocks,
            "source": f.hasharr(x),
            "file": file.name,
            "n": len(data),
            "sha": f.sha(file),
        },
    )
    print("stored", idx, split, len(data), f.check_temp(), flush=True)


@torch.inference_mode()
def main(blocks):
    b = f.start()
    with f.sampler(b, 2):
        bank = QuietBank(b)
        for idx in range(32):
            collect(b, bank, idx, blocks)
    f.write("complete.json", {"trajectories": 32, "blocks": blocks, "release": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int, default=24)
    main(parser.parse_args().blocks)
