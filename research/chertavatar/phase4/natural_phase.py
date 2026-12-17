"""Does spatial phase guidance survive live prompt changes and regional cues?"""

import argparse
from collections import Counter

from .phaseangle import FACTOR, RESTART, ProtectedPhase


class Factor(ProtectedPhase):
    natural = True
    methods = FACTOR

    def __init__(self):
        super().__init__()
        self.slots = {}
        self.events = Counter()

    def prime(self, b, args):
        from phase3.graphs import streaming
        from phase3.interval_cues import RegionCue
        from phase3.lip_attention import LipAudio

        LipAudio(b).check_layout(b)
        self.engine = streaming(args)
        self.engine.interval_cue = RegionCue(b.device)
        self.engine.prime(b)

    def load(self, data, who):
        self.current = who.rsplit("-", 1)[1]
        return super().load(data, who)

    def configure(self, runner, arm):
        from phase3.lip_attention import location

        position = self.methods.index(arm)
        source = self.methods[position % 3]
        name = "mouthCue" if position >= 3 else "joint0"
        cues = self.engine.interval_cue
        if self.current not in self.slots:
            self.slots[self.current] = cues.materialize(location(self.current))
        cues.regions = self.slots[self.current]

        def stage(pcm):
            packet = pcm.reshape(23, -1)
            cues.stage(name, packet)
            self.events[arm] += cues.pending[0].bit_count()

        self.attach(runner, arm, source, stage)

    def verify(self):
        return {"calls": self.calls, "intervals": dict(self.events)}


def main():
    import fixed as f
    import torch

    from phase3.graphs import streaming_options

    from .panel import execute

    p = argparse.ArgumentParser(description=__doc__)
    streaming_options(p)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--fresh", choices=("cuefresh", "cuethin"))
    mode.add_argument("--dose", action="store_true")
    mode.add_argument("--band", action="store_true")
    mode.add_argument("--pose", action="store_true")
    mode.add_argument("--observed", action="store_true")
    mode.add_argument("--forecast", action="store_true")
    mode.add_argument("--harmonic", action="store_true")
    mode.add_argument("--isolate", action="store_true")
    mode.add_argument("--late", action="store_true")
    mode.add_argument("--depth", action="store_true")
    mode.add_argument("--solver", action="store_true")
    mode.add_argument("--closing", action="store_true")
    mode.add_argument("--holdword", action="store_true")
    mode.add_argument("--tailgain", action="store_true")
    args = p.parse_args()
    if (
        args.freeze_text
        or not args.cue_cache
        or args.swap_cues
        or (f.WIDTH, f.HEIGHT) != (512, 384)
    ):
        p.error("Use dynamic control with a fixed 512 text bank")
    args.seed = 12879
    args.seed_offset = 86203
    args.cases = list(range(8))
    args.shifts = list(RESTART)
    args.period_ms = 1280
    args.rest_ms = 500
    if args.fresh:
        from .depth import NEW_SEED, OFF_GRID, NewPhase

        args.seed = 72591
        args.seed_offset = NEW_SEED
        args.shifts = list(OFF_GRID)
        experiment = NewPhase(args.fresh)
        args.family = args.fresh
    elif args.dose:
        from .isolate import RealTail

        experiment = RealTail()
        args.family = "bodydose"
    elif args.band:
        from .feature_band import BandTrial

        experiment = BandTrial()
        args.family = "bodyband"
    elif args.pose:
        from .body_text import LocalTrial

        experiment = LocalTrial()
        args.family = "bodytext"
    elif args.observed:
        from .observed import Observed

        experiment = Observed()
        args.family = "bodykeys"
    elif args.forecast:
        from .continuation import DraftSignal

        experiment = DraftSignal()
        args.family = "bodyfill"
    elif args.harmonic:
        from .harmonic import Harmonics

        experiment = Harmonics()
        args.family = "harmonic"
    elif args.isolate:
        from .isolate import Isolate

        experiment = Isolate()
        args.family = "striplight"
    elif args.late:
        from .depth import LateTrial

        experiment = LateTrial()
        args.family = "cuelast"
    elif args.depth:
        from .depth import LayerTrial

        experiment = LayerTrial()
        args.family = "cueread"
    elif args.solver:
        from .solver_cue import SolverTrial

        experiment = SolverTrial()
        args.family = "solvergates"
    elif args.tailgain:
        from .closing import TailTrial

        experiment = TailTrial()
        args.family = "tailgain"
    elif args.holdword:
        from .closing import WordGuard

        experiment = WordGuard()
        args.family = "holdword"
    elif args.closing:
        from .closing import Closing

        experiment = Closing()
        args.family = "closing"
    else:
        experiment = Factor()
        args.family = "factor"
    with torch.inference_mode():
        execute(args, experiment)


if __name__ == "__main__":
    main()
