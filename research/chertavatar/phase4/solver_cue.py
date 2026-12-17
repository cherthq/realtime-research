"""Move exactly the same silence flags between the two denoiser evaluations.

Keep the standard step-0 history, noise and time schedule. For each step,
a persistent gate controls only the second text read on active video rows.
Capture both addresses in the same model, without branches inside replay.
"""

from contextlib import contextmanager

from .closing import Closing

# Location, gain at sigma 1, gain at sigma 0.909375. These are *indices*
# in one fixed sampler. The second evaluation is still quite noisy.
ALLOCATION = {
    "joint": ("joint0", 0.0, 0.0),
    "cueLip": ("mouthCue", 1.0, 1.0),
    "firstLip": ("mouthCue", 1.0, 0.0),
    "secondLip": ("mouthCue", 0.0, 1.0),
    "halfEach": ("mouthCue", 0.5, 0.5),
    "secondUp": ("aboveCue", 0.0, 1.0),
}


def split_cue():
    from phase3.interval_cues import RegionCue

    class SolverCue(RegionCue):
        treatment = None
        binding = False

        def __init__(self, device):
            super().__init__(device)
            self.per_step = tuple(
                self.mask.new_zeros(self.mask.shape) for _ in range(2)
            )

        def prepare(self, arm, packet):
            if self.pending_name is not None or self.binding:
                raise RuntimeError("Previous cue was not consumed")
            self.stage(ALLOCATION[arm][0], packet)
            return self.pending[0].bit_count()

        def select(self, profile):
            # prime() renders each profile before the first study is bound.
            # Capture both zeroed tensors at the addresses replay will use.
            if (
                self.treatment is None
                and self.pending_name is None
                and not self.binding
            ):
                super().select(profile)
                for target in self.per_step:
                    target.zero_()
                return
            if (
                self.binding
                or self.treatment is None
                or self.pending_name != ALLOCATION[self.treatment][0]
            ):
                raise RuntimeError("No matching staged cue")
            code = self.pending[0]
            super().select(profile)
            for step, gain in enumerate(ALLOCATION[self.treatment][1:]):
                # This runs once per half, before either graph. Inactive
                # sites are zero including immediately after a mode change.
                target = self.per_step[step]
                if gain == 0:
                    target.zero_()
                else:
                    target.copy_(self.mask)
                    if gain != 1:
                        target.mul_(gain)
                if profile != "quiet":
                    self.applied[(self.treatment, step)] += gain * code.bit_count()

        @contextmanager
        def install(self, model, bank, step):
            # Parent's closure reads self.mask during execution/capture.
            # Restore the ordinary scratch area after the graph binds the
            # address. The addresses themselves never change on replay.
            if self.binding or step not in (0, 1):
                raise RuntimeError("Invalid solver capture")
            self.binding = True
            scratch, self.mask = self.mask, self.per_step[step]
            try:
                with super().install(model, bank, step):
                    yield
            finally:
                self.mask = scratch
                self.binding = False

    return SolverCue


class SolverTrial(Closing):
    methods = tuple(ALLOCATION)

    def load(self, data, who):
        self.current = who.rsplit("-", 1)[1]
        return {"allocation": ALLOCATION}

    def prime(self, b, args):
        from phase3.graphs import streaming

        self.engine = streaming(args)
        self.engine.interval_cue = split_cue()(b.device)
        self.engine.interval_cue.applied = self.applied
        self.engine.prime(b)

    def verify(self):
        report = super().verify()
        report["applied"] = {
            m: [self.applied[(m, s)] for s in range(2)] for m in self.methods
        }
        return report
