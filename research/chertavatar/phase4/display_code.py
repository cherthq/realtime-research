"""Apply a held-out direction at the VAE input, never to autoregressive state.

Only for ordered offline 16-tick renders. The digest and quiet decision for
each window stay in the private output. A server supporting rollback would
need to persist both the speech flag and the last four decisions per edge.
"""

import argparse
from contextlib import contextmanager

import numpy as np

METHODS = ("joint", "gapDown", "scrambled")
TICK = 1920
QUIET = 32768**2 * 10 ** (-48 / 10)
VOICE = 32768**2 * 10 ** (-42 / 10)
SEED_OFFSET = 1926203


class Gate:
    """Use the last two, current eight and four following 40 ms audio ticks."""

    def __init__(self):
        self.left = np.zeros(2, bool)
        self.active = False
        self.history = (False,) * 4

    def next(self, pcm):
        if pcm.shape != (23 * TICK,) or pcm.dtype != np.int16:
            raise ValueError("Require a 16+7 window of signed, mono 48 kHz samples")
        energy = np.square(pcm.reshape(23, TICK).astype(np.float32)).mean(1)
        quiet = np.r_[self.left, energy < QUIET]
        before = self.history
        choices = []
        for t in (0, 8):
            # Leading synthetic silence never starts a mouth intervention.
            choices.append(self.active and bool(quiet[t : t + 14].all()))
            self.active |= bool((energy[t : t + 8] >= VOICE).any())
        self.left = quiet[16:18].copy()
        self.history = (*before[-2:], *choices)
        return (*before, *choices)


def apply(z, axis, flags, start, end):
    # 4 preceding codes, the active two and (on a first half) two draft
    # codes. Committed choices are replayed on the overlap every time.
    if (
        z.shape != (1, 128, 8, 12, 16)
        or axis.shape != (128, 12, 16)
        or len(flags) != 6
        or (start, end) not in {(0, 16), (16, 32), (0, 32)}
    ):
        raise ValueError("Invalid decoder window")
    if not any(flags):
        return z
    display = z.clone()
    for i, active in enumerate(flags):
        if active:
            display[:, :, start // 8 + i].sub_(axis)
    return display


class Trial:
    methods = METHODS
    natural = True

    def __init__(self):
        self.axes = {}
        self.records = {}

    def observe(self, b):
        return None

    def load(self, data, key):
        import fixed as f
        import torch
        from inputs import cases

        from phase3.axis_design import CONFIRM

        from .direction import TRIALS, axis, sha

        self.key = key
        if key not in self.axes:
            record = next(x for x in cases() if x["key"] == key)
            j = int(key.split("-")[1]) - 1
            (owner,) = (job for job in TRIALS if CONFIRM[job][0] == record["who"])
            item, exclude = axis(f.ROOT.parent, owner, j)
            if exclude != record["pcm_sha"]:
                raise ValueError("One target recording leaked into fitting")
            field = item["field"]
            self.axes[key] = torch.as_tensor(
                field, dtype=self.b.dtype, device=self.b.device
            )
            self.records[key] = {"basis": sha(field), "fit": owner, "exclude": exclude}
        return self.records[key]

    def prime(self, b, args):
        from phase3.graphs import streaming

        self.engine = streaming(args)
        self.engine.prime(b)

    def stage(self, arm):
        return self.engine

    @contextmanager
    def paired(self, b, case, arm, head, anchor):
        import fixed as f

        if self.key != case["key"] or arm not in METHODS:
            raise ValueError("Wrong held-out direction")
        self.trace = []
        yield head, anchor
        f.append(
            "decisions.jsonl",
            {
                "key": self.key,
                "shift": case["shift"],
                "method": arm,
                "events": self.trace,
            },
        )

    def configure(self, runner, arm):
        decode = runner.decode_window
        render = runner.render
        gate = Gate()
        trace = [] if not hasattr(self, "trace") else self.trace
        flags = ()
        axis = self.axes[self.key][int(arm == "scrambled")]
        calls = 0

        def edit(decoder, z, start, end, *args, **kw):
            nonlocal calls
            if start != (calls % 2) * 16:
                raise ValueError("Unexpected rollback during the sequential probe")
            calls += 1
            if arm != "joint":
                z = apply(z, axis, flags, start, end)
            return decode(decoder, z, start, end, *args, **kw)

        def step(observed, *args, **kw):
            nonlocal flags
            if len(trace) != calls:
                raise ValueError("Expected one decoder window per packet")
            flags = gate.next(observed)
            trace.append(int(flags[-2]) + 2 * int(flags[-1]))
            return render(observed, *args, **kw)

        runner.decode_window = edit
        runner.render = step


def main():
    import fixed as f
    import torch

    from phase3.graphs import streaming_options

    from .panel import execute
    from .phaseangle import RESTART

    p = argparse.ArgumentParser(description=__doc__)
    streaming_options(p)
    args = p.parse_args()
    if (
        args.freeze_text
        or not args.cue_cache
        or args.swap_cues
        or (f.WIDTH, f.HEIGHT) != (512, 384)
    ):
        p.error("Expected the joint, 512-pixel replay path")
    args.seed = 11179
    args.seed_offset = SEED_OFFSET
    args.cases = list(range(8))
    args.shifts = list(RESTART)
    args.period_ms = 1280
    args.rest_ms = 500
    args.family = "gapcode"
    with torch.inference_mode():
        execute(args, Trial())


if __name__ == "__main__":
    main()
