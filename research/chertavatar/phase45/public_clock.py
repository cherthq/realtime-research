"""A four-step timing test that needs neither a sampler file nor private audio."""

import argparse
import random
import time

from .external import opening, pad, panel, pcm

ORDER = 521223
MODES = {
    "whole": ("native", "whole"),
    "split": ("split", "fast"),
    "cached": ("native",),
}


def main():
    import fixed as f
    import torch
    from phase3 import thermal
    from phase4.deferred import install
    from .baseline import digest, engine, measure, pose, solver

    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("arm", choices=MODES)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--cool", type=float, default=0.38)
    a = p.parse_args()
    src = f.ROOT.parent / a.source
    roster = panel(src)
    if a.pilot:
        roster = roster[:1]
    f.write("protocol.json", {**vars(a), "roster": roster, "order_seed": ORDER})
    modes = MODES[a.arm]
    rng = random.Random(ORDER)
    b = f.start(teacher_only=True)
    n = 0
    exact = 0
    with torch.inference_mode(), solver(b, 4):
        h, _, _ = pose(b, "call02", 313743)
        if a.arm == "cached":
            from realtime.gpu.prompt_cache import FixedPromptCache

            g = None
            b.prompt_cache = FixedPromptCache(
                b.modules.transformer.velocity_model.transformer_blocks,
                4,
                b.listening.profiles,
            )
            b._warm_history_shapes()
            b.prompt_cache.freeze()
            f.put(b, h)
        elif a.arm == "split":
            # Retain separate front and back storage for resuming any continuation.
            g = engine(b, (), 16, preflight=True, resident=True)
            install(g)
            g.defer_prefix = True
        else:
            g = engine(b, (), 32)
        for mode in modes:
            torch.cuda.empty_cache()
            measure(b, h, pad(pcm(src, roster[0])), 0, mode, g)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before = thermal.sample()
        for item in roster:
            key, seed, data, keep, blocks, initial = opening(b, item, src)
            parents = dict.fromkeys(modes, initial)
            for i in range(blocks):
                order = list(modes)
                rng.shuffle(order)
                states = []
                at = 32 * i
                used = keep[(keep >= at) & (keep < at + 32)] - at
                for mode in order:
                    parents[mode], y, stats = measure(
                        b, parents[mode], data, at, mode, g
                    )
                    if b.position != (f.START + at + 32) * f.FS or not f.exact(
                        b.sink, initial[4]
                    ):
                        raise ValueError("Invalid prefix or modified sink")
                    sha, state = f.hasharr(y), digest(parents[mode])
                    states.append((sha, state))
                    f.append(
                        "blocks.jsonl",
                        dict(
                            key=key,
                            seed=seed,
                            i=i,
                            method=mode,
                            sha=sha,
                            state=state,
                            saved=f.hasharr(y[used]),
                            **stats,
                        ),
                    )
                    if a.cool:
                        time.sleep(a.cool)
                n += 1
                if len(order) == 2:
                    exact += int(states[0] == states[1])
                if i % 24 == 0:
                    thermal.verify(before, thermal.sample())
            print(key, n, exact, flush=True)
            thermal.verify(before, thermal.sample())
        f.write(
            "complete.json",
            dict(
                blocks=n,
                exact=exact if len(modes) > 1 else None,
                cases=len(roster),
                peak=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
                eager=g.eager if g else None,
                replay=g.replays if g else None,
                counters=thermal.verify(before, thermal.sample()),
            ),
        )


if __name__ == "__main__":
    main()
