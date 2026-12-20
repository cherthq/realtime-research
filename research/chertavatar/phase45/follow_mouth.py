"""Fork identical four-step histories through the real response buffer and renderer.

The only changed input to a future pair is outside the first packet's support.
Exact midpoint comparisons are deliberately expensive and excluded from timing.
"""

import argparse
import hashlib
import json
import time

import numpy as np

from .replicate import SEEDS
from .sequence import FS, signal
from .size_repeat import PCM

PEOPLE = ("call08", "call06", "call05", "call10")


def audio(mixed):
    if hashlib.sha256(mixed.tobytes()).hexdigest() != PCM:
        raise ValueError("Changed recording mixture")
    source = mixed[37 * FS : 101 * FS]
    future = np.zeros(103 * FS, np.int16)
    future[32 * FS : 54 * FS] = source[: 22 * FS]
    history = np.pad(source, (0, 7 * FS))
    return (np.zeros_like(history), history), (np.zeros_like(future), future)


def requests(samples, position):
    from realtime.contracts import ResponseBuffer
    from research.chertavatar.phase2.stream import Edge, preview

    q = ResponseBuffer()
    q.replace("test", samples)
    for i in range(6):
        item, start, count = preview(q, Edge(i + 1, position + i * 16 * FS), 7, True)
        observed = np.concatenate((item.pcm, item.lookahead))
        if count != 16 * FS or start != i * count or len(observed) != 23 * FS:
            raise ValueError("Unexpected packet")
        if not np.array_equal(observed, samples[start : start + 23 * FS]):
            raise ValueError("Playback changed the samples")
        yield observed
        for _ in range(16):
            q.next()


def bank_digest(bank):
    """Hash each projection separately to keep host memory bounded."""
    import fixed as f

    root = hashlib.sha256()
    if not bank:
        raise ValueError("No retained projections")
    for k in sorted(bank):
        for z in bank[k]:
            root.update(str((k, tuple(z.shape), z.dtype)).encode())
            root.update(f.hasharr(z).encode())
    return root.hexdigest()


def midpoint(point):
    import fixed as f

    from .baseline import digest

    if len(point.pcm) != 16 * FS or np.any(point.pcm) or not point.cache.populated:
        raise ValueError("Missing silent midpoint")
    data = {
        "state": digest(point.state),
        "pcm": f.hasharr(point.pcm),
        "latents": [f.hasharr(z) for z in point.latents],
        "kv": bank_digest(point.kv),
    }
    for name in ("projections", "video_bank"):
        if hasattr(point.cache, name):
            data[name] = bank_digest(getattr(point.cache, name))
    return data


def continuation(b, g, entry, samples):
    import fixed as f

    from phase3.engine import Renderer

    from .baseline import digest

    f.put(b, entry)
    r = Renderer(b, engine=g, trim=False)
    packet = requests(samples, entry[0])
    first = next(packet)
    if np.any(first):
        raise ValueError("Speech visible to first packet")
    y = [r.render(first, 2, None)]
    mid = midpoint(r.cursor)
    for x in packet:
        y.append(r.render(x, 2, None))
    if r.cursor.position != entry[0] + 96 * FS or len(r.cursor.pcm):
        raise ValueError("Lost a sample")
    return np.concatenate(y), mid, digest(r.cursor.state)


def save_visual(name, frames, row):
    import fixed as f

    if frames.shape != (96, 384, 512, 3) or frames.dtype != np.uint8:
        raise ValueError("Invalid display group")
    np.save(f.ROOT / f"{name}.npy", frames, allow_pickle=False)
    f.append("clips.jsonl", dict(name=name, sha=f.hasharr(frames), **row))


def forks(b, g, who, seed, histories, futures, pilot):
    import fixed as f
    import torch

    from phase3 import thermal
    from phase3.rollout import open_portrait

    from . import boundary
    from .baseline import digest, measure

    base, _ = open_portrait(b, who, seed, include_heldout=True)
    states = []
    for past, clip in enumerate(histories):
        state = base
        for t in (0, 32):
            state, _, _ = measure(b, state, clip, t, "fast", g)
            time.sleep(0.28)
        states.append(state)
    if not torch.equal(states[0][2], states[1][2]):
        raise ValueError("Unmatched randomness at fork")
    stem = f"{who}-{seed}"
    for past, state in enumerate(states):
        label = f"{stem}-{past}"
        if not past and not pilot:
            folder = f.ROOT / stem
            folder.mkdir()
            (folder / "history").mkdir()
            sha = boundary.save(folder, 2, state)
            f.write(
                f"{stem}/protocol.json",
                {
                    "style": False,
                    "before": sha,
                    "state": digest(state),
                    "image": who,
                    "seed": seed,
                },
            )
        pair = []
        # AB or BA followed by an exact repeat of A. Future is never chosen from output.
        swap = (int(who[-2:]) + seed + past) % 2
        for i, future in enumerate([swap, 1 - swap, swap]):
            frames, mid, end = continuation(b, g, state, futures[future])
            now = {
                "prefix": f.hasharr(frames[:16]),
                "mid": mid,
                "rgb": f.hasharr(frames),
                "end": end,
            }
            pair.append(now)
            if i < 2 and not pilot:
                save_visual(
                    f"{label}-{future}",
                    frames,
                    {
                        "portrait": who,
                        "seed": seed,
                        "past": past,
                        "future": future,
                        "arm": "split",
                        "start": digest(state),
                        "end": end,
                    },
                )
            time.sleep(0.35)
        repeat = pair[0] == pair[2]
        rec = {
            "portrait": who,
            "seed": seed,
            "past": past,
            "pilot": pilot,
            "swap": swap,
            "repeat": repeat,
            "rgb_equal": pair[0]["prefix"] == pair[1]["prefix"],
            "state_equal": pair[0]["mid"] == pair[1]["mid"],
            "changed_later": pair[0]["rgb"] != pair[1]["rgb"],
            "tests": pair,
        }
        f.append("prefix.jsonl", rec)
        print(
            label,
            {k: v for k, v in rec.items() if k != "tests"},
            thermal.sample(),
            flush=True,
        )
        if not repeat or not rec["changed_later"]:
            raise ValueError("Unstable control or missing speech")


def whole(b, g, source, who, seed, samples):
    from phase3.rollout import open_portrait

    from . import boundary
    from .baseline import digest, measure

    stem = f"{who}-{seed}"
    root = source / stem
    row = json.loads((root / "protocol.json").read_text())
    initial, _ = open_portrait(b, who, seed, include_heldout=True)
    state = boundary.restore(root, 2, initial[4], row)
    if digest(state) != row["state"] or who != row["image"] or seed != row["seed"]:
        raise ValueError("Different entry to whole block")
    ys = []
    for t in range(0, 96, 32):
        state, frames, _ = measure(b, state, samples, t, "whole", g)
        ys.append(frames)
        time.sleep(0.28)
    save_visual(
        stem + "-whole",
        np.concatenate(ys),
        {
            "portrait": who,
            "seed": seed,
            "past": 0,
            "future": 0,
            "arm": "whole",
            "start": row["state"],
            "end": digest(state),
        },
    )
    print("matched", stem, flush=True)


def main():
    import fixed as f
    import torch

    from phase3 import thermal
    from phase3.rollout import open_portrait
    from phase4.deferred import install

    from .baseline import engine, measure, solver

    p = argparse.ArgumentParser()
    p.add_argument("--whole-from")
    a = p.parse_args()
    split = a.whole_from is None
    histories, futures = audio(signal(24, True))
    if not split:
        source = f.ROOT.parent / a.whole_from
        if json.loads((source / "complete.json").read_text())["clips"] != 64:
            raise ValueError("Missing completed fork test")
    f.write(
        "protocol.json",
        {
            "seeds": SEEDS,
            "people": PEOPLE,
            "pcm": PCM,
            "inputs": [f.hasharr(x) for x in histories + futures],
            "split": split,
        },
    )
    b = f.start()
    before = thermal.sample()
    with torch.inference_mode(), solver(b, 4):
        h, _ = open_portrait(b, "call02", SEEDS[0])
        g = engine(
            b,
            width=16 if split else 32,
            preflight=split,
            resident=split,
            serial=not split,
        )
        if split:
            install(g)
            g.defer_prefix = True
        measure(b, h, histories[0], 0, "fast" if split else "whole", g)
        torch.cuda.empty_cache()
        if split:
            for who in ("call02", "call07"):
                forks(b, g, who, SEEDS[0], histories, futures, True)
        for who in PEOPLE:
            for seed in SEEDS:
                if split:
                    forks(b, g, who, seed, histories, futures, False)
                else:
                    whole(b, g, source, who, seed, futures[0])
                time.sleep(1)
        delta = thermal.verify(before, thermal.sample())
        f.write(
            "complete.json",
            {
                "clips": 64 if split else 16,
                "counters": delta,
                "peak": torch.cuda.max_memory_allocated(),
            },
        )


if __name__ == "__main__":
    main()
