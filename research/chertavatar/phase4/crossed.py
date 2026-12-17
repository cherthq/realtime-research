"""Transfer the matched 32- versus 16-tick controls to the 4 × 10 panel."""

import argparse
import json

from . import solver_grid
from .depth import LateTrial
from .generalization import PORTRAITS, SEED, roster

# job -> (existing, digest-checked anchor, number of evaluations, methods)
SCHEDULE = {
    f"cross{code}{tag}": (reference, steps, methods)
    for code, reference in zip(("a", "b"), SEED, strict=True)
    for tag, steps, methods in (
        ("4", 4, ("adaptive",)),
        ("2", 2, ("adaptive",)),
        ("split", 2, ("joint", "hold28")),
    )
}


DESIGNS = {**SCHEDULE, **solver_grid.DESIGN}


class Panel:
    design = staticmethod(roster)

    def calibrate(self, b, d, ref):
        import fixed as f
        from inputs import digest

        p = d["who"]
        data = json.loads((f.ROOT.parent / "regions" / "regions.json").read_text())
        h = digest(f.REPO / "realtime" / "demo-avatars" / (p + ".png"))
        if data[p]["sha"] != h:
            raise ValueError("Changed portrait")
        self.sample = {"image": h, "pcm": d["pcm_sha"], "reference": d["video_sha"]}


class Adaptive(Panel):
    renderer = "adaptive"
    methods = ("adaptive",)

    def observe(self, b):
        return None

    def load(self, data, who):
        return self.sample


class Guarded(Panel, LateTrial):
    methods = ("joint", "hold28")

    def load(self, data, who):
        return {**super().load(data, who), **self.sample}


def main():
    import fixed as f
    import torch

    from phase3.graphs import streaming_options

    from .panel import execute

    cli = argparse.ArgumentParser(description=__doc__)
    streaming_options(cli)
    cli.add_argument("family", choices=tuple(DESIGNS))
    args = cli.parse_args()
    if (
        args.freeze_text
        or not args.cue_cache
        or args.swap_cues
        or (f.WIDTH, f.HEIGHT) != (512, 384)
    ):
        cli.error("Expected the automatic 512 cue schedule")
    ref, args.native_steps, arms = DESIGNS[args.family]
    offset, args.seed_offset = SEED[ref]
    args.seed = 3813 + offset
    args.shifts = [offset]
    args.cases = list(range(4 * len(PORTRAITS)))
    args.period_ms = 1280
    args.rest_ms = 500
    experiment = Adaptive() if arms == Adaptive.methods else Guarded()
    if args.family in solver_grid.DESIGN:
        args.schedule = solver_grid.levels(args.family)
        args.adapter = False
        experiment.sampler = solver_grid.unadapted
    if experiment.methods != arms:
        raise ValueError("Unexpected model")
    with torch.inference_mode():
        execute(args, experiment)


if __name__ == "__main__":
    main()
