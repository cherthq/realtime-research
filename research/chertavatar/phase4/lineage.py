"""Matched native multi-turn controls, without changes to any deployed worker.

Each branch has a private history, shares seeds with the continuous split
study, and publishes only its own complete trajectory for offline scoring.
The two-step setting loads the frozen adapter. Four steps use the base.
"""

import argparse
import random
import time

import numpy as np

JOBS = ("lineage4", "lineage2")
METHODS = ("native", "adaptive")
PERIOD = 1.28


def launch(job):
    import fixed as f
    import torch
    from phase1_sweep import feed
    from research.chertavatar.phase2.bench import native

    from phase3 import thermal
    from phase3.rollout import open_portrait, waveform

    from .trajectory import roster

    portraits, n, seed = roster(job)
    steps = int(job[-1])
    x = waveform(n)
    f.write(
        "protocol.json",
        {
            "study": job,
            "seed": seed,
            "blocks": n,
            "portraits": portraits,
            "arms": METHODS,
            "pcm": f.hasharr(x),
            "steps": steps,
            "adapter": steps == 2,
            "period": PERIOD,
            "context": 39,
            "initial": f.START,
        },
    )
    count = 0
    shuffle = random.Random(14820)
    b = f.start()
    with torch.inference_mode(), f.sampler(b, steps):
        before = thermal.sample()
        for j, who in enumerate(portraits):
            h, initial = open_portrait(b, who, seed + j, include_heldout=True)
            np.save(f.ROOT / (who + ".npy"), initial, allow_pickle=False)
            proof = {}
            parents = dict.fromkeys(METHODS, h)
            for m in METHODS:
                f.put(b, h)
                policy = "joint" if m == "adaptive" else "two"
                proof[m] = f.hasharr(native(b, feed(x, 0), policy))
                time.sleep(0.65)
            f.append(
                "guards.jsonl",
                {
                    "portrait": who,
                    "seed": seed + j,
                    "initial": f.hasharr(initial),
                    "proof": proof,
                },
            )
            for i in range(n):
                order = list(METHODS)
                shuffle.shuffle(order)
                draws = set()
                for rank, m in enumerate(order):
                    start = time.monotonic()
                    f.put(b, parents[m])
                    policy = "joint" if m == "adaptive" else "two"
                    rgb, t = f.timed(native, b, feed(x, 32 * i), policy)
                    if b.position != (f.START + 32 * (i + 1)) * f.FS or not f.exact(
                        b.sink, h[4]
                    ):
                        raise ValueError("Wrong native clock or changed identity sink")
                    parents[m] = f.take(b)
                    raw = f.hasharr(rgb)
                    if not i and raw != proof[m]:
                        raise ValueError("First native block was not repeatable")
                    noise = f.hasharr(b.generator.get_state())
                    draws.add(noise)
                    np.save(f.ROOT / f"{who}-{m}-{i}.npy", rgb, allow_pickle=False)
                    f.append(
                        "blocks.jsonl",
                        {
                            "portrait": who,
                            "method": m,
                            "i": i,
                            "rank": rank,
                            "noise": noise,
                            "sha": raw,
                            "total": t,
                            "silence": n // 3 <= i < n // 2,
                            "latent": f.hasharr(b.previous[0]),
                            "sound": f.hasharr(b.previous[1]),
                        },
                    )
                    count += 1
                    time.sleep(max(0, PERIOD - (time.monotonic() - start)))
                if len(draws) != 1:
                    raise ValueError("Native draws disagree")
                if i % 8 == 0:
                    print(who, i, count, f.check_temp(), flush=True)
                    thermal.verify(before, thermal.sample())
            del parents, h
    f.write(
        "complete.json",
        {
            "n": count,
            "thermal_us": thermal.verify(before, thermal.sample()),
            "allocated": torch.cuda.max_memory_allocated(),
            "reserved": torch.cuda.max_memory_reserved(),
            "release": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=JOBS)
    launch(parser.parse_args().job)
