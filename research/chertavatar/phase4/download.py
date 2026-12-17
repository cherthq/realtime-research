"""Bounded host staging for the single-owner interruptible renderer.

The backend remains responsible for validation. A window can borrow the
staging buffer only inside one synchronous generate() call. WindowRenderer
copies both its normal result and both parts of a speculative pair.
"""

from contextlib import contextmanager
from unittest.mock import patch

from .transfer import Slab

INTERVALS = ((0, 16), (16, 32), (0, 32))
METHODS = ("balance", "pageHalf", "locked", "lockedHalf")


class Readback:
    def __init__(self, width, *, locked, partial, paper_grid=False):
        self.partial = partial
        self.free = True
        # Separate zero-padded slabs keep non-requested slots deterministic,
        # including when the previous transaction was a speculative pair.
        self.slots = {
            (a, b): Slab.make(width, a, b, locked=locked, paper_grid=paper_grid)
            for a, b in (INTERVALS if partial else [(0, 32)])
        }
        self.count = [0, 0, 0]
        self.transferred = 0
        self.resident = sum(slot.data.numel() for slot in self.slots.values())

    @contextmanager
    def bind(self, backend, start, stop):
        if not self.free or (start, stop) not in INTERVALS:
            raise ValueError("Expected one active half or one speculative pair")
        self.free = False
        alive = True
        copied = False

        def receive(frames):
            nonlocal copied
            if not alive or copied:
                raise ValueError("A packet owns the slab exactly once")
            slot = self.slots[(start, stop) if self.partial else (0, 32)]
            result = slot.borrow(frames)
            self.transferred += slot.data[slot.start : slot.stop].numel()
            self.count[INTERVALS.index((start, stop))] += 1
            copied = True
            return result

        try:
            with patch.object(backend, "_readback", receive):
                yield
            if not copied:
                raise ValueError("The backend did not use its readback")
        finally:
            self.free = True
            alive = False


class Panel:
    renderer = "balance"
    methods = METHODS

    def __init__(self, width):
        self.width = width

    def observe(self, b):
        return None

    def load(self, data, who):
        return {"methods": self.methods}

    def prime(self, b, args):
        import fixed as f

        from phase3.graphs import streaming

        self.engine = streaming(args)
        self.engine.prime(b)
        self.readers = {}
        self.ms = {}
        for name in METHODS[1:]:
            self.readers[name], self.ms[name] = f.timed(
                lambda k: Readback(
                    self.width,
                    locked=k.startswith("locked"),
                    partial=k.endswith("Half"),
                ),
                name,
            )

    def stage(self, arm):
        return self.engine

    def configure(self, runner, arm):
        runner.readback = self.readers.get(arm)

    def verify(self):
        if not all(a.free for a in self.readers.values()):
            raise ValueError("Active transfer")
        return {
            name: {
                "count": r.count,
                "bytes": r.transferred,
                "resident": r.resident,
                "setup": self.ms[name],
            }
            for name, r in self.readers.items()
        }


def main():
    import argparse
    import sys

    from realtime import geometry

    if "fixed" in sys.modules or "realtime.contracts" in sys.modules:
        raise RuntimeError("Configure the grid before importing the GPU renderer")
    geometry.WIDTH, geometry.HEIGHT = 768, 576
    import fixed as f
    import torch

    from phase3.graphs import streaming_options

    from .panel import execute

    p = argparse.ArgumentParser(description=__doc__)
    streaming_options(p)
    args = p.parse_args()
    if (f.WIDTH, f.HEIGHT) != (768, 576) or not args.freeze_text or args.cue_cache:
        p.error("Use packed 768 at the steady speaking prompt")
    args.seed = 911
    args.seed_offset = 0
    args.rest_ms = 1500
    args.period_ms = 1280
    args.cases = [0, 1]
    args.shifts = [0, 8, 16, 24]
    with torch.inference_mode():
        execute(args, Panel(f.WIDTH))


if __name__ == "__main__":
    main()
