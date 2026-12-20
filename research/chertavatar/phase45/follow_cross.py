"""Exploratory crossed silent state and noise study after an idle reopening."""

import argparse
import itertools
import json
import time

import numpy as np

from . import boundary
from .follow_mouth import PEOPLE, SEEDS, audio, save_visual
from .sequence import signal


def main():
    import fixed as f
    import torch

    from phase3 import thermal
    from phase4.deferred import install

    from .baseline import digest, engine, measure, pose, solver

    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument(
        "--factor-from",
        help="Split the two retained visual codes, verifying the first study.",
    )
    cfg = p.parse_args()
    src = f.ROOT.parent / cfg.source
    if json.loads((src / "complete.json").read_text())["clips"] != 64:
        raise ValueError("Missing forks")
    recs = [json.loads(t) for t in (src / "clips.jsonl").read_text().splitlines()]
    original = {
        (t["portrait"], t["seed"]): t for t in recs if not t["past"] and not t["future"]
    }
    reference = {}
    if cfg.factor_from:
        check = f.ROOT.parent / cfg.factor_from
        if json.loads((check / "complete.json").read_text())["diagonals"] != 16:
            raise ValueError("Missing random-stream control")
        for t in (check / "clips.jsonl").read_text().splitlines():
            record = json.loads(t)
            reference[record["portrait"], record["past"], record["seed"]] = record
        if len(reference) != 64:
            raise ValueError("Unpaired control")
    x = audio(signal(24, True))[1][0]
    f.write(
        "protocol.json",
        {
            "portraits": PEOPLE,
            "seeds": SEEDS,
            "pcm": f.hasharr(x),
            "source": cfg.source,
            "factor": cfg.factor_from,
        },
    )
    b = f.start()
    before = thermal.sample()
    with torch.inference_mode(), solver(b, 4):
        warm, _, _ = pose(b, "call02", SEEDS[0])
        g = engine(b, width=16, preflight=True, resident=True)
        install(g)
        g.defer_prefix = True
        measure(b, warm, x, 0, "fast", g)
        torch.cuda.empty_cache()
        for who in PEOPLE:
            pool = {}
            for seed in SEEDS:
                h, _, _ = pose(b, who, seed)
                folder = src / f"{who}-{seed}"
                row = json.loads((folder / "protocol.json").read_text())
                q = boundary.restore(folder, 2, h[4], row)
                if digest(q) != original[who, seed]["start"]:
                    raise ValueError("Checkpoint drift")
                pool[seed] = q
            for past, anchor in itertools.product(
                SEEDS, SEEDS if cfg.factor_from else (None,)
            ):
                h = pool[past]
                chosen = pool[anchor] if anchor is not None else h
                for seed, noise in pool.items():
                    entry = (
                        *h[:2],
                        noise[2].clone(),
                        h[3],
                        (chosen[4][0].clone(), h[4][1]),
                        *h[5:],
                    )
                    changed = ([2] if past != seed else []) + (
                        [4] if anchor not in (None, past) else []
                    )
                    if [
                        i
                        for i, (a, c) in enumerate(zip(digest(h), digest(entry)))
                        if a != c
                    ] != changed:
                        raise ValueError("Unexpected change to the boundary")
                    current = entry
                    video = []
                    for t in (0, 32, 64):
                        current, frames, _ = measure(b, current, x, t, "fast", g)
                        video.append(frames)
                        time.sleep(0.35)
                    y = np.concatenate(video)
                    if (anchor is None and past == seed) or anchor == past:
                        prior = (
                            reference[who, past, seed]
                            if cfg.factor_from
                            else original[who, past]
                        )
                        if (
                            f.hasharr(y) != prior["sha"]
                            or digest(current) != prior["end"]
                        ):
                            raise ValueError("Original outcome not reproduced")
                    save_visual(
                        f"{who}-{past}-{seed}"
                        + (f"-{anchor}" if cfg.factor_from else ""),
                        y,
                        {
                            "arm": "factor" if cfg.factor_from else "cross",
                            "portrait": who,
                            "seed": seed,
                            "past": past,
                            "future": 0,
                            "anchor": anchor,
                            "start": digest(entry),
                            "end": digest(current),
                        },
                    )
                print(
                    "matched four draws",
                    who,
                    past,
                    anchor,
                    thermal.sample(),
                    flush=True,
                )
            time.sleep(1)
        f.write(
            "complete.json",
            {
                "clips": 256 if cfg.factor_from else 64,
                "diagonals": 64 if cfg.factor_from else 16,
                "counters": thermal.verify(before, thermal.sample()),
            },
        )


if __name__ == "__main__":
    main()
