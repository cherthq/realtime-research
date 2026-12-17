"""Exercise preemption, different cue epochs and stale-branch replacement.

Comparisons never grant the reference an oracle prefix. Both arms use the same
committed PCM *and* the same lookahead up to and including the edit boundary.
"""

import argparse

import fixed as f
import numpy as np
import torch
from inputs import cases
from phase1_sweep import pcm
from research.chertavatar.phase2 import RenderAborted
from research.chertavatar.phase2.proof import compare
from research.chertavatar.phase2.windows import WindowRenderer

from phase3 import thermal
from phase3.engine import Renderer
from phase3.rollout import open_portrait
from phase4.cut_trial import positions
from phase4.deferred import install

from .baseline import digest, engine


class Trip:
    def __init__(self, g, count):
        self.g = g
        self.limit = g.replays + count

    def is_set(self):
        return self.g.replays >= self.limit


def measure(b, h, g, lead, correct, stale, interrupt, alternate, *, wrap=None):
    def fresh():
        f.put(b, h)
        return WindowRenderer(b)

    r = fresh()
    if wrap is not None:
        wrap(r)
    front = r.render(lead, 2, None)
    truth = r.render(correct, 3, None)
    target = r.cursor.state
    f.put(b, h)
    graph = Renderer(b, engine=g, trim=False)
    if wrap is not None:
        wrap(graph)
    initial = graph.cursor
    y, front_cost = f.timed(graph.render, lead, 2, None)
    mid = graph.cursor
    if not np.array_equal(front, y):
        raise ValueError("Changed committed front")
    partial = None
    if interrupt:

        def aborted():
            try:
                graph.render(stale, 2, None, stop=Trip(g, interrupt))
            except RenderAborted:
                return True
            raise ValueError("Did not observe cancellation")

        _, partial = f.timed(aborted)
        if graph.cursor is not mid:
            raise ValueError("Stale cursor after cancel")
        compare(f.take(b), mid.state)
    generated = graph.render(stale, 2, None)
    if np.array_equal(generated, truth):
        raise ValueError("Edit had no effect")
    if alternate:
        # Take the wrong branch far enough to overwrite the shared workspace.
        graph.render(lead[::-1].copy(), 2, None)
    graph.restore(mid)
    repaired, cost = f.timed(graph.render, correct, 3, None)
    end = graph.cursor.state
    compare(target, end)
    if not np.array_equal(truth, repaired):
        raise ValueError("Discarded continuation contaminated repair")
    # Reissue the block, so the next draw exercises the previous snapshot again.
    graph.restore(initial)
    if not np.array_equal(graph.render(lead, 2, None), front):
        raise ValueError("Fresh prefix mismatch")
    graph.restore(mid)
    if not np.array_equal(graph.render(correct, 3, None), truth):
        raise ValueError("Read-after-overwrite mismatch")
    compare(graph.cursor.state, target)
    return {
        "front": front_cost,
        "repair": cost,
        "cancel_ms": partial,
        "alternate": alternate,
        "cut_step": interrupt,
        "prefix": f.hasharr(front),
        "suffix": f.hasharr(repaired),
        "stale": f.hasharr(generated),
        "state": digest(end),
    }


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--preflight", action="store_true")
    a.add_argument("--resident", action="store_true")
    a.add_argument("--host-cues", choices=("warm", "cold", "serial"))
    a.add_argument("--serial", action="store_true")
    a.add_argument("--defer", action="store_true")
    a.add_argument("--drop", nargs="*", default=[])
    a.add_argument("--portraits", default="call02,call07")
    a.add_argument("--steps", type=int, choices=(2, 4), default=4)
    a.add_argument("--seed", type=int, default=200512)
    a.add_argument("--cool", type=float, default=0.25)
    args = a.parse_args()
    sources = cases()[::2]
    if len(sources) != 4 or len({v["pcm_sha"] for v in sources}) != 4:
        raise ValueError("Fixtures changed")
    b = f.start()
    n = 0
    with torch.inference_mode(), f.sampler(b, args.steps):
        open_portrait(b, "call02", args.seed)
        g = engine(
            b,
            args.drop,
            16,
            serial=args.serial,
            preflight=args.preflight,
            resident=args.resident,
            host_cues=args.host_cues,
        )
        if args.defer:
            install(g)
        quiet = np.zeros(23 * f.FS, dtype=np.int16)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before = thermal.sample()
        for k, who in enumerate(args.portraits.split(",")):
            h, _ = open_portrait(b, who, args.seed + k, include_heldout=True)
            for j, row in enumerate(sources):
                x = pcm(row)
                for i, t in enumerate(positions(row)):
                    sound = x[t * f.FS : (t + 23) * f.FS]
                    if len(sound) != len(quiet) or not np.any(sound[: 16 * f.FS]):
                        raise ValueError("Empty speech")
                    if i == 0:
                        lead, good, bad = quiet, sound, quiet
                    else:
                        lead = sound
                        good = quiet
                        bad = x[(t + 16) * f.FS : (t + 39) * f.FS]
                        if not np.any(bad[: 16 * f.FS]):
                            bad = sound
                    span = t + 16 if i else 0
                    rec = measure(
                        b,
                        h,
                        g,
                        lead,
                        good,
                        bad,
                        0 if args.serial else 1 + n % args.steps,
                        bool((k + j + i) % 2),
                    )
                    f.append(
                        "replay.jsonl",
                        dict(
                            who=who,
                            source=j,
                            edit="cancel" if i else "restart",
                            cut=span,
                            pcm=f.hasharr(lead),
                            **rec,
                        ),
                    )
                    print(who, j, i, rec["front"], rec["repair"])
                    n += 1
                    if args.cool:
                        import time

                        time.sleep(args.cool)
                    thermal.verify(before, thermal.sample())
        f.write(
            "complete.json",
            dict(
                **vars(args),
                samples=n,
                peak=torch.cuda.max_memory_allocated(),
                counters=g.workspace.counts if args.defer else {},
            ),
        )


if __name__ == "__main__":
    main()
