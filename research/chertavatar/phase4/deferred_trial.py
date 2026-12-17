"""Compare eager copies, released midpoints and retained alternatives."""

import argparse

from .deferred import install

METHODS = ("balance", "released", "retained")


class Panel:
    methods = METHODS
    renderer = "balance"

    def __init__(self):
        self.keep = None
        self.result = {}

    def observe(self, b):
        return None

    def load(self, data, who):
        return {"methods": METHODS}

    def prime(self, b, args):
        from phase3.graphs import streaming

        self.engine = streaming(args)
        self.engine.prime(b)
        self.workspace = install(self.engine)
        self.mode = None

    def finish(self):
        # The final half has no next writer. Drain separately.
        w = self.workspace
        w.clear()
        self.keep = None
        if self.mode is not None:
            totals = self.result.setdefault(self.mode, dict.fromkeys(w.counts, 0))
            for k, v in w.counts.items():
                totals[k] += v
                w.counts[k] = 0

    def stage(self, arm):
        self.finish()
        self.mode = arm
        self.workspace.enabled = arm != "balance"
        return self.engine

    def configure(self, runner, arm):
        # Hold the previous midpoint across one more writer, as the scheduler
        # may when a speculative listening segment is not yet committed.
        # Call the class method to avoid a cycle through the runner.
        from functools import partial

        bound = runner.render
        method = bound.__func__
        import weakref

        def forward(p, *a, **kw):
            r = p()
            image = method(r, *a, **kw)
            if arm == "retained" and len(r.cursor.pcm):
                self.keep = r.cursor
            return image

        runner.render = partial(forward, weakref.ref(runner))

    def verify(self):
        self.finish()
        return self.result


def pressure(b, engine, h, item):
    import fixed as f
    import numpy as np
    import torch
    from phase1_sweep import pcm
    from research.chertavatar.phase2.proof import compare

    from phase3.engine import Renderer

    f.put(b, h)
    x = pcm(item)
    k = (item["offset"] + item["restart"]) * f.FS
    sound = x[k : k + 23 * f.FS].copy()
    quiet = np.zeros_like(sound)
    if not np.any(sound) or len(sound) != 23 * f.FS:
        raise ValueError("Missing speech")
    bank = engine.workspace
    start = dict(bank.counts)
    r = Renderer(b, engine=engine, gain=1.0)
    cuts = []
    # Hold two old branches while occupying the scratch region with a
    # third. No tensor inspection, forced fallback or explicit flush.
    for i, (first, second) in enumerate(
        ((quiet, sound), (sound, quiet), (sound, sound))
    ):
        r.render(first, i + 1, "speaking")
        mid = r.cursor
        expected = r.render(second, i + 1, "speaking")
        cuts.append((mid, second, expected, r.cursor))
    if bank.counts["write"] != start["write"] + 2:
        raise ValueError("Expected two copy-on-overwrite operations")
    # Restoring a different suffix is another writer. It must preserve
    # the third branch before replacing scratch with the first.
    for j in (0, 2, 1, 0, 1, 2):
        saved, second, expected, end = cuts[j]
        r.restore(saved)
        actual = r.render(second, j + 1, "speaking")
        compare(r.cursor.state, end.state)
        if not torch.equal(
            r.cursor.decoder_context, end.decoder_context
        ) or not np.array_equal(actual, expected):
            raise ValueError("Different images or state after overwriting buffers")
    if (
        bank.counts["read"] != start["read"]
        or bank.counts["write"] != start["write"] + 3
    ):
        raise ValueError("Restore did not preserve the live suffix")
    f.append(
        "overwrite.jsonl",
        {
            "key": item["key"],
            "branches": len(cuts),
            "writes": 3,
            "replayed": 6,
            "exact": True,
        },
    )


def verify(args):
    import fixed as f
    from inputs import cases
    from phase1_sweep import shifted

    from phase3 import guards, thermal
    from phase3.graphs import streaming

    f.write("protocol.json", vars(args))
    b = f.start()
    engine = streaming(args)
    with f.sampler(b, 2):
        for i, item in enumerate(cases()[:4]):
            h = f.fresh(b, item["who"], item["seed"])
            if not i:
                engine.prime(b)
                w = install(engine)
                start = thermal.sample()
            if args.overwrite:
                pressure(b, engine, h, shifted(item, 0))
            else:
                guards.check(b, engine, h, shifted(item, 0))
            w.clear()
            print(item["key"], w.counts, f.check_temp(), flush=True)
    if not all(
        (w.hits, w.restores, w.counts["consumed"], args.overwrite or engine.eager)
    ):
        raise ValueError("Missing continuation, restore or fallback")
    f.write(
        "complete.json",
        {
            "guards": 4,
            "thermal_us": thermal.verify(start, thermal.sample()),
            "graphs": engine.stats(),
            "snapshots": w.counts,
            "release": False,
        },
    )


def main():
    import fixed as f
    import torch

    from phase3.graphs import streaming_options

    from .panel import execute

    p = argparse.ArgumentParser(description=__doc__)
    streaming_options(p)
    p.add_argument("--guards", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.overwrite and not args.guards:
        p.error("--overwrite requires --guards")
    if (f.WIDTH, f.HEIGHT) != (512, 384) or args.cue_cache != args.guards:
        p.error("Changing cues for the guard test, steady speaking for timing")
    with torch.inference_mode():
        if args.guards:
            return verify(args)
        args.seed = 5791
        args.seed_offset = 0
        args.rest_ms = 1250
        args.period_ms = 1280
        args.cases = [0, 1, 2, 3]
        args.shifts = [0, 8, 16, 24]
        execute(args, Panel())


if __name__ == "__main__":
    main()
