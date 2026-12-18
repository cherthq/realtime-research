"""Measure bounded-history behavior over 30 minutes of uninterrupted media."""

import argparse
import time

import fixed as f
import numpy as np
import torch

from phase3 import thermal
from phase3.engine import Renderer
from phase4.deferred import install

from .baseline import engine, measure, pose, solver
from .exposure import RULES
from .illumination import EXTRA, construct, setup
from .horizon import CYCLE, audio, count, sample


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=int, default=1800)
    p.add_argument("--portrait", default="call07")
    p.add_argument("--seed", type=int, default=127135)
    p.add_argument("--steps", type=int, choices=(2, 4), default=4)
    p.add_argument("--mode", choices=("whole", "fast"), default="fast")
    p.add_argument("--style", action="store_true")
    p.add_argument("--lowmem", action="store_true")
    p.add_argument("--boundaries", action="store_true")
    p.add_argument(
        "--record-rng",
        action="store_true",
        help="Retain private pre-block generator states for the offline risk test",
    )
    p.add_argument("--match")
    p.add_argument("--mixture", action="store_true")
    p.add_argument("--guard", choices=[*RULES, *EXTRA], default="plain")
    p.add_argument("--cool", type=float, default=0.23)
    a = p.parse_args()
    if a.guard != "plain" and (a.steps != 4 or a.style or a.match):
        raise ValueError("Guard is evaluated separately on the raw four-step path")
    if a.style and a.mode != "fast":
        raise ValueError("Style requires split")
    if a.style and a.boundaries:
        raise ValueError("Capture an unstyled run")
    expected = None
    n = count(a.seconds)
    if a.mixture and (
        a.seconds != 900
        or a.mode != "fast"
        or a.steps != 4
        or a.style
        or a.lowmem
        or not a.record_rng
        or a.guard not in ("plain", "weak")
        or a.match
        or a.boundaries
    ):
        raise ValueError("Only the paired mixed challenge uses this soundtrack")
    x = audio(n, a.mixture)
    if a.match:
        import json

        src = f.ROOT.parent / a.match
        protocol = json.loads((src / "protocol.json").read_text())
        expected = [
            json.loads(v)["sha"]
            for v in (src / "blocks.jsonl").read_text().splitlines()
        ]
        if (
            len(expected) < n
            or not (src / "complete.json").exists()
            or any(
                getattr(a, key) != protocol[key]
                for key in ("mode", "steps", "portrait", "style", "seed")
            )
        ):
            raise ValueError("Incomplete or unrelated reference")
    f.write("protocol.json", dict(**vars(a), blocks=n, pcm=f.hasharr(x), cycle=CYCLE))
    b = f.start()
    with torch.inference_mode(), solver(b, a.steps):
        projection = setup(b, a.portrait, [a.guard])
        h, _, _ = pose(b, "call02", a.seed)
        drop = ("swap_cues", "cue_cache", "normalized_text") if a.lowmem else ()
        split = a.mode == "fast"
        g = engine(
            b, drop, 16 if split else 32, serial=split and a.steps == 4 and not a.lowmem
        )
        if split:
            install(g)
            g.defer_prefix = True
        measure(b, h, x, 0, a.mode, g, trim=a.style)
        state, initial, style = pose(b, a.portrait, a.seed, a.style)
        np.save(f.ROOT / "start.npy", initial, allow_pickle=False)
        if a.mixture:
            from .baseline import digest

            f.write("initial.json", dict(rgb=f.hasharr(initial), state=digest(state)))
        first = state
        guard = None
        if a.guard != "plain":
            from .probe import observe, order

            guard = construct(order(state[5][0]), a.guard, projection)
        if a.style:
            style = Renderer(b, engine=g, trim=True, **style)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before = thermal.sample()
        tic = time.perf_counter()
        emitted = 0
        unique = set()
        last_frame = None
        frozen = 0
        random_states = []
        for i in range(n):
            extra = {}
            if a.record_rng:
                random_states.append(state[2].detach().cpu().clone())
            if a.boundaries:
                from .boundary import save

                extra["before"] = save(f.ROOT, i, state)
            if guard is not None:
                # Include preparation and trace transfer in the budget for the
                # first packet. This upper-bounds the instrumented overhead.
                start = time.perf_counter()
                guard.reset(order(state[5][0]))
                with observe(split, guard):
                    state, y, r = measure(b, state, x, i * 32, a.mode, g)
                extra.update(guard.info())
                total = (time.perf_counter() - start) * 1e3
                r["front"] += total - r["ms"]
                r["ms"] = total
            else:
                state, y, r = measure(
                    b, state, x, i * 32, a.mode, g, trim=a.style, style=style
                )
            if state[0] != f.FS * (f.START + 32 * (i + 1)) or not f.exact(
                first[4], state[4]
            ):
                raise RuntimeError("Broken stream")
            sha = f.hasharr(y)
            if expected is not None and sha != expected[i]:
                raise ValueError(("Reference drift", i))
            unique.add(sha)
            # Light and motion traces at every tick plus selected original
            # RGB for independent offline scoring.
            mini = y[:, 2::6, 2::6].astype(np.int16)
            last = mini[:1] if last_frame is None else last_frame
            v = np.abs(np.diff(np.concatenate((last, mini)), axis=0)).mean(
                axis=(1, 2, 3)
            )
            last_frame = mini[-1:].copy()
            frozen += int(sum(v[1 if i == 0 else 0 :] == 0.0))
            keep = sample(i, n)
            images = y[keep]
            np.save(f.ROOT / f"sample-{i}.npy", images, allow_pickle=False)
            emitted += len(images)
            f.append(
                "blocks.jsonl",
                dict(
                    portrait=a.portrait,
                    method=a.mode,
                    i=i,
                    sha=sha,
                    sampled=f.hasharr(images),
                    phase=i % CYCLE,
                    clock=state[0],
                    active=torch.cuda.memory_allocated(),
                    reserved=torch.cuda.memory_reserved(),
                    light=mini.mean(axis=(1, 2, 3)).round(3).tolist(),
                    move=v.round(4).tolist(),
                    **extra,
                    **r,
                ),
            )
            if i % 24 == 0 or i == n - 1:
                print(
                    i + 1,
                    n,
                    round(r["ms"], 1),
                    torch.cuda.memory_allocated(),
                    round(time.perf_counter() - tic, 2),
                )
                thermal.verify(before, thermal.sample())
            if a.cool:
                time.sleep(a.cool)
        thermal.verify(before, thermal.sample())
        if random_states:
            rng = torch.stack(random_states).numpy()
            np.save(f.ROOT / "states.npy", rng, allow_pickle=False)
        f.write(
            "complete.json",
            {
                "samples": n,
                "recorded": f.hasharr(rng) if random_states else None,
                "ticks": n * 32,
                "unique": len(unique),
                "selected": emitted,
                "frozen": frozen,
                "peak": torch.cuda.max_memory_allocated(),
                "reserved": torch.cuda.max_memory_reserved(),
                "wall": time.perf_counter() - tic,
                "replay": g.replays,
                "eager": g.eager,
            },
        )


if __name__ == "__main__":
    main()
