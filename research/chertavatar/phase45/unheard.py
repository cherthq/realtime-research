"""Separate obsolete acoustic context from committed video. See UNHEARD.md."""

import argparse
import random
import time

import numpy as np

from .design import DEVELOPMENT, TRANSFER
from .sequence import FS

CUTS = (120, 305, 485)
SEED = 18122026


def audio_at(pcm, tick):
    """Sixteen preceding ticks, the target packet and seven lookahead ticks."""
    if tick < 0 or pcm.dtype != np.int16 or pcm.ndim != 1:
        raise ValueError("Expected aligned 48 kHz mono PCM")
    y = np.zeros(39 * FS, np.int16)
    left = max(tick - 16, 0)
    y[(left + 16 - tick) * FS :] = pcm[left * FS : (tick + 23) * FS]
    return y


def audible(x, ms):
    if ms not in CUTS or x.shape != (39 * FS,) or x.dtype != np.int16:
        raise ValueError("Unexpected cut")
    n = 16 * FS + ms * 48
    if not np.any(x[n : 32 * FS]):
        raise ValueError("No cancelled sound")
    repaired = x.copy()
    repaired[n:] = 0
    return repaired


def entry(source, method, ms, x, encode):
    """Change only the last archived audio, never the previous picture."""
    if method in ("full", "silent", "heard"):
        return source
    if method not in ("recode", "pcm"):
        raise ValueError("Unknown experiment")
    repaired = audible(x, ms)
    v, a = source[5]
    if method == "recode":
        a = a.clone()
        a[:, :, 16:].copy_(encode(repaired))
    return (*source[:3], repaired[: 32 * FS].copy(), source[4], (v, a), source[6])


def projection(b, prev, pcm, *, front=False):
    import history
    import torch

    w = history.worker
    if len(prev) != 32 * FS or len(pcm) != 39 * FS or w.SAMPLE_RATE != 48000:
        raise ValueError("Require the original steady-state window")
    samples = np.concatenate((prev, pcm))
    with torch.autocast("cuda", dtype=b.dtype):
        wave = (
            torch.from_numpy(samples.astype(np.float32) / 32768)
            .to(b.device)[None, None]
            .repeat(1, 2, 1)
        )
        z = w.encode_audio(w.Audio(wave, w.SAMPLE_RATE), b.modules.audio_encoder)
        begin = 39 if front else 55
        return z[:, :, begin : begin + 16].contiguous()


def render(b, g, h, clips):
    import fixed as f
    from phase3.engine import Renderer

    f.put(b, h)
    r = Renderer(b, engine=g, trim=False)
    front = r.render(clips[0], 2, None)
    old = r.render(clips[1], 2, None)
    return front, old, r.cursor.state


def next_idle(b, g, repaired, quiet):
    import fixed as f
    from phase3.engine import Renderer

    f.put(b, repaired)
    return Renderer(b, engine=g, trim=False).render(quiet, 3, None)


def trial(b, g, h, x, prefix, cooldown, order):
    import fixed as f
    from .baseline import digest

    def encode(o):
        return projection(b, h[3], o)

    silent = np.zeros_like(x)
    hold = x[: 23 * FS]
    idle = silent[: 23 * FS]
    front, full, actual = render(b, g, h, (hold, x[16 * FS :]))
    if not np.array_equal(x[: 32 * FS], actual[3]) or not actual[5][1][:, :, 16:].equal(
        encode(x)
    ):
        raise ValueError("Undamaged acoustic state did not reproduce")
    time.sleep(cooldown)
    seed = digest(actual)
    branches = {("full", 0): (full, actual)}
    _, last, still = render(b, g, h, (idle, idle))
    branches["silent", 0] = last, still
    time.sleep(cooldown)
    for ms in CUTS:
        y = audible(x, ms)
        head, old, heard = render(b, g, h, (hold, y[16 * FS :]))
        if not np.array_equal(front, head) or not np.array_equal(
            y[: 32 * FS], heard[3]
        ):
            raise ValueError("Changed picture before replacement or wrong waveform")
        if not actual[5][1][:, :, :16].equal(heard[5][1][:, :, :16]):
            raise ValueError("Prefix audio was re-encoded")
        branches["heard", ms] = old, heard
        for mode in ("pcm", "recode"):
            branches[mode, ms] = full, actual
        time.sleep(cooldown)

    labels = list(branches)
    order.shuffle(labels)
    for method, ms in labels:
        old, original = branches[method, ms]
        repaired, fix = f.timed(entry, original, method, ms, x, encode)
        new, delay = f.timed(next_idle, b, g, repaired, idle)
        state = digest(repaired)
        if state[:3] + state[4:6] != seed[:3] + seed[4:6]:
            raise ValueError("Clock, draw or reference changed")
        if method in ("recode", "pcm"):
            expected = digest(branches["heard", ms][1])
            if (
                state[3] != expected[3]
                or state[6] != seed[6]
                or state[7] != (seed[7] if method == "pcm" else expected[7])
                or state[8] != seed[8]
                or full is not old
            ):
                raise ValueError("Acoustic edit changed an invariant")
        images = np.concatenate((old, new))
        tag = f"{prefix}-{method}-{ms}"
        np.save(f.ROOT / f"{tag}.npy", images, allow_pickle=False)
        f.append(
            "branches.jsonl",
            dict(
                id=prefix,
                method=method,
                cut=ms,
                previous=f.hasharr(old),
                latent=state[6],
                sound=state[7],
                pcm=state[3],
                cue=state[8],
                sha=f.hasharr(images),
                repair=fix,
                packet=delay,
                total=fix + delay,
            ),
        )
        time.sleep(cooldown * 0.7)
    if digest(actual) != seed:
        raise ValueError("Mutated original")
    return len(labels)


def main():
    import fixed as f
    import torch
    from inputs import cases
    from phase1_sweep import pcm
    from phase3 import thermal
    from phase4.cut_trial import positions
    from phase4.deferred import install

    from .baseline import engine, pose, solver

    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("pilot", "dev", "transfer"))
    p.add_argument("--cool", type=float, default=0.28)
    a = p.parse_args()
    people = TRANSFER if a.split == "transfer" else DEVELOPMENT
    sources = cases()[::2]
    if len(sources) != 4 or len({r["pcm_sha"] for r in sources}) != 4:
        raise ValueError("Expected four different audio sources")
    stimuli = [
        (i, j, audio_at(pcm(row), t))
        for i, row in enumerate(sources)
        for j, t in enumerate(positions(row))
    ]
    if a.split == "pilot":
        people = people[:1]
        stimuli = stimuli[:1]
    for _, _, wave in stimuli:
        for ms in CUTS:
            audible(wave, ms)
    f.write(
        "protocol.json",
        dict(
            **vars(a),
            people=people,
            seed=SEED,
            cuts=CUTS,
            pcm=[f.hasharr(v) for _, _, v in stimuli],
        ),
    )
    b = f.start()
    n = 0
    order = random.Random(SEED)
    with torch.inference_mode(), solver(b, 4):
        warm, _, _ = pose(b, "call02", SEED)
        g = engine(b, serial=True)
        install(g)
        g.defer_prefix = True
        y = np.zeros(23 * FS, np.int16)
        render(b, g, warm, (y, y))
        next_idle(b, g, warm, y)
        torch.cuda.empty_cache()
        ready = thermal.sample()
        for who in people:
            h, _, _ = pose(b, who, SEED + int(who[-2:]))
            for i, j, x in stimuli:
                prefix = f"{who}-{i}-{j}"
                n += trial(b, g, h, x, prefix, a.cool, order)
                print(prefix, n, flush=True)
                thermal.verify(ready, thermal.sample())
        f.write(
            "complete.json",
            dict(samples=n, arms=11, peak=torch.cuda.max_memory_allocated()),
        )


if __name__ == "__main__":
    main()
