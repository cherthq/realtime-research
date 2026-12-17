"""Revisit an eight-tick presentation quantum without adding recorded lookahead.

On the first render the upstream model evaluates all four codes. For subsequent
commits request only missing codes, updating the temporary forecast used by
the bidirectional decoder. The sampler restores the original state and noise at
each call. Only the prefix that covers past output can become a checkpoint.
"""

import argparse
from contextlib import contextmanager

from .heap_policy import stationary

TRIALS = {"qstale": ("stale8",), "qreach": ("rolling8",)}


def forecast(offset, size):
    if size != 8 or offset not in (0, 8, 16, 24):
        raise ValueError("Only aligned quarters can refresh a draft")
    # Front already evaluates the full block. A front's query extent is
    # otherwise unused; preserve the size contract for warmup.
    return 32 - offset if offset else size


class Rolling:
    natural = True
    renderer = "joint"

    def __init__(self, job):
        self.job = job
        self.methods = TRIALS[job]
        self.cycles = 0

    def observe(self, b):
        return None

    def load(self, data, who):
        return {"shape": "rolling" if self.job == "qreach" else "initial"}

    def prime(self, b, args):
        from phase3.graphs import streaming

        self.engine = streaming(args)
        self.engine.window = 8
        if self.job == "qreach":
            self.engine.query_extent = forecast
        self.engine.prime(b, reclaim=True)

    def stage(self, arm):
        return self.engine

    def configure(self, runner, arm):
        if (arm,) != self.methods or runner.step != 8 or runner.look != 7:
            raise ValueError(
                "A matched eight-tick renderer with seven future ticks is required"
            )
        if self.job == "qstale":
            runner.quarter_fill = "qDraft"

    @contextmanager
    def paired(self, b, d, arm, h, anchor):
        with stationary(True) as before:
            if not before["objects"]:
                raise RuntimeError("Expected frozen weights and warm graph objects")
            yield h, anchor
        self.cycles += 1

    def verify(self):
        return {
            "restorations": self.cycles,
            "widths": [
                forecast(i, 8) if self.job == "qreach" else 8 for i in range(0, 32, 8)
            ],
        }


def main():
    import fixed as f
    import torch

    from phase3.graphs import streaming_options

    from .panel import execute
    from .phaseangle import RESTART

    parser = argparse.ArgumentParser(description=__doc__)
    from . import prompt_length, quarter_input

    parser.add_argument(
        "family",
        choices=TRIALS
        | prompt_length.TRIALS
        | quarter_input.TRIALS
        | quarter_input.REPEAT,
    )
    streaming_options(parser)
    args = parser.parse_args()
    if (
        (f.WIDTH, f.HEIGHT) != (512, 384)
        or not args.cue_cache
        or args.swap_cues
        or args.freeze_text
    ):
        parser.error("Use the 512 dynamic renderer without text swapping")
    args.cases = list(range(8))
    args.seed, args.seed_offset = 12879, 86203
    args.shifts = list(RESTART)
    args.period_ms = 1280
    args.rest_ms = 1600
    if args.family in quarter_input.REPEAT:
        from .depth import NEW_SEED, OFF_GRID

        args.seed, args.seed_offset = 72591, NEW_SEED
        args.shifts = list(OFF_GRID)
        args.rest_ms = 500
    with torch.inference_mode():
        if args.family in TRIALS:
            trial = Rolling(args.family)
        elif args.family in prompt_length.TRIALS:
            trial = prompt_length.study(args.family)
        else:
            trial = quarter_input.study(args.family)
        execute(args, trial)


if __name__ == "__main__":
    main()
