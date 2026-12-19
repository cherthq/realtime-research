"""One interruptible stream and one buffered stream, with one set of graphs."""

import argparse
import time

from . import shared
from .metronome import wait_for


BURST = 6
REST = 10000


def plan(offset, blocks, bursts=False):
    if bursts and blocks != shared.N:
        raise ValueError("Bursts are defined over the full panel")
    if offset not in (0, 640) or blocks <= 0:
        raise ValueError("Only the two matched release clocks")
    for i in range(blocks):
        # At a tie, dispatch the packet with the earlier deadline.
        for release, limit, part in sorted(
            ((0, 640, "front"), (offset, 1280, "whole"), (640, 640, "back"))
        ):
            delay = i // BURST * REST if bursts else 0
            yield i, part, release + i * 1280 + delay, limit


def trials(pilot):
    return list(shared.matrix())[: 2 if pilot else None]


def main():
    from contextlib import ExitStack
    import numpy as np
    import torch
    import fixed as f

    from phase3 import thermal
    from phase3.engine import Renderer
    from phase4.deferred import install
    from . import baseline as base
    from .sequence import signal

    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group()
    group.add_argument("--pilot", action="store_true")
    group.add_argument("--bursts", action="store_true")
    p.add_argument("--heap", choices=("observe", "sweep", "freeze"))
    a = p.parse_args()
    if a.heap and not a.bursts:
        p.error("The memory study applies to the six-block burst test only")
    if (f.WIDTH, f.HEIGHT) != (512, 384):
        raise ValueError("Use 512 × 384")
    n = 6 if a.pilot else shared.N
    pcm = {t: signal(shared.N, t == "mixed") for t in shared.CLIPS}
    digests = {k: f.hasharr(x) for k, x in pcm.items()}
    refs = {"mixed": ("mixsplit", "fast"), "quiet": ("singlepath", "whole")}
    reference = {
        t: shared.reference(f.ROOT.parent / src, t, shared.N, digests[t], kind)
        for t, (src, kind) in refs.items()
    }
    f.write(
        "protocol.json",
        dict(
            n=n,
            clock=1280,
            pcm=digests,
            seed=shared.SEED,
            steps=4,
            trials=trials(a.pilot),
            pilot=a.pilot,
            heap=a.heap,
            rest_ms=REST if a.bursts else 0,
            burst_blocks=BURST if a.bursts else 0,
        ),
    )
    b = f.start()
    with torch.inference_mode(), base.solver(b, 4), ExitStack() as shutdown:
        before = thermal.sample()
        base.open_portrait(b, "call02", shared.SEED)
        g = base.engine(b, serial=True)
        install(g)
        torch.cuda.empty_cache()
        observer = None
        if a.heap:
            from .heap_observer import capture

            observer = shutdown.enter_context(capture(a.heap, f.append))
        count = matched = late = 0
        for k, (offset, order) in enumerate(trials(a.pilot)):
            bank = {}
            for person, track in order:
                time.sleep(5)
                seed = shared.SEED + int(person[-2:]) - 1
                (h, im, _), elapsed = f.timed(base.pose, b, person, seed)
                f.put(b, h)
                renderer = Renderer(b, engine=g, trim=False)
                # Keep the split graph's execution layout. The buffered caller
                # uses its complete result and never consumes a midpoint.
                if track == "quiet":
                    renderer.step = 32
                thumb = f.hasharr(im)
                if thumb != reference[track][0][person]:
                    raise ValueError("Opening mismatch")
                bank[track] = (renderer, person, seed, h[4])
                f.append(
                    "guards.jsonl",
                    dict(
                        trial=k, portrait=person, track=track, initial=thumb, ms=elapsed
                    ),
                )
                thermal.verify(before, thermal.sample())
            time.sleep(5)
            start = time.perf_counter() + 0.05
            if observer:
                observer.open(k, start)
            first = None
            for i, part, when, limit in plan(offset, n, a.bursts):
                track = "quiet" if part == "whole" else "mixed"
                due = start + when / 1000
                dispatched = wait_for(due)
                r, person, b.seed, anchor = bank[track]
                b.reference = r.reference
                tick = i * 32 + (16 if part == "back" else 0)
                if r.cursor.position != (f.START + tick) * f.FS or (
                    part == "back"
                ) != bool(len(r.cursor.pcm)):
                    raise ValueError("Stale checkpoint")
                frame = r.render(
                    pcm[track][tick * f.FS : (tick + r.step + 7) * f.FS], 2, None
                )
                torch.cuda.synchronize()
                done = time.perf_counter()
                if r.cursor.position != (f.START + tick + r.step) * f.FS or not f.exact(
                    r.cursor.state[4], anchor
                ):
                    raise ValueError("Wrong stream")
                rec = dict(
                    trial=k,
                    i=i,
                    part=part,
                    portrait=person,
                    offset=offset,
                    release=when,
                    limit=limit,
                    queue=(dispatched - due) * 1000,
                    service=(done - dispatched) * 1000,
                    late=(done - due) * 1000 > limit,
                )
                if part == "front":
                    first = frame
                else:
                    if part == "back":
                        frame = np.concatenate((first, frame))
                        first = None
                    stamp = (f.hasharr(frame), base.digest(r.cursor.state))
                    if stamp != reference[track][1][person, i]:
                        raise ValueError(
                            f"Different result {k=} {part=} {person=} {i=}"
                        )
                    matched += 1
                    rec.update(sha=stamp[0], state=stamp[1])
                f.append("blocks.jsonl", rec)
                count += 1
                late += int(rec["late"])
                if i % (BURST if a.bursts else 8) == (
                    BURST - 1 if a.bursts else 7
                ) and part == ("back" if offset == 0 else "whole"):
                    thermal.verify(before, thermal.sample())
            thermal.verify(before, thermal.sample())
            if observer:
                observer.close(torch.cuda.memory_allocated())
            print(k, offset, count, matched, late, flush=True)
            if a.pilot and late:
                break
        f.write(
            "complete.json",
            dict(
                samples=count,
                exact=matched,
                late=late,
                delta=thermal.verify(before, thermal.sample()),
                peak=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
                events=g.workspace.counts,
            ),
        )


if __name__ == "__main__":
    main()
