"""Depth ablation of the mixed-packet text read on the two denoising evaluations."""

from collections import Counter
from unittest.mock import patch

from .closing import TailTrial, tail_type

# Indices into four consecutive groups, not individual layer numbers.
GROUPS = {
    "joint": (),
    "tailRamp": (0, 1, 2, 3),
    "band16": (0,),
    "band20": (1,),
    "band24": (2,),
    "band28": (3,),
    "middle8": (1, 2),
}


LATE = {k: GROUPS[k] for k in ("joint", "tailRamp", "band28")}
LATE.update({f"band{16 + i * 4}": (i,) for i in range(4, 8)})
LATE.update(hold28=GROUPS["band28"], hold16=GROUPS["tailRamp"])
PANELS = {"cueread": GROUPS, "cuelast": LATE}


OFF_GRID = (2, 10, 19, 30)
NEW_SEED = 815009
CHECKS = {
    "cuefresh": (
        "joint",
        "tailRamp",
        "band28",
        "hold28",
        "hold16",
        "above28",
        "leave28",
    ),
    "cuethin": ("joint", "band28", "hold28"),
}
BANDS = GROUPS | LATE | dict.fromkeys(("above28", "leave28"), GROUPS["band28"])


def depths(arm):
    return tuple(i for g in BANDS[arm] for i in range(16 + g * 4, 20 + g * 4))


def depth_type(late=False, *, compact=False):
    from phase3.interval_cues import LAYERS

    if tuple(LAYERS) != depths("tailRamp"):
        raise ValueError("Unexpected quiet layers")

    class Cue(tail_type()):
        layers = depths("band28") if compact else (range(16, 48) if late else LAYERS)

        def __init__(self, device):
            super().__init__(device)
            self.masks = tuple(
                self.mask.new_zeros(self.mask.shape)
                for _ in range(len(self.layers) // 4)
            )
            self.encountered = set()
            self.index = None
            self.active = None

        def projected(self, bank, offset):
            self.index = offset // 8
            return super().projected(bank, offset)

        def wrap(self, original, quiet_k, quiet_v):
            # install() looks up the key and value together, immediately
            # before constructing the corresponding attention wrapper.
            if self.index not in self.layers:
                raise ValueError("Missing layer binding")
            self.encountered.add(self.index)
            at = self.masks[(self.index - self.layers[0]) // 4]
            self.index = None
            fn = super().wrap(original, quiet_k, quiet_v)

            def apply(*args, **kwargs):
                with patch.object(self, "mask", at):
                    return fn(*args, **kwargs)

            return apply

        def prepare(self, arm, packet):
            if any(i not in self.layers for i in depths(arm)):
                raise ValueError("The graph does not contain this band")
            self.active = arm
            self.treatment = "joint" if arm == "joint" else "tailRamp"
            count = super().prepare(self.treatment, packet)
            if arm == "leave28":
                from phase3.phaseclock import quiet_groups

                first, second = quiet_groups(packet)
                self.avoid = int(first) + 2 * int(second)
            return count

        def select(self, profile):
            if (
                self.active in ("hold28", "hold16", "leave28", "above28")
                and profile == "onset"
                and self.pending[0] == 2
                and self.length < 4
            ):
                # Leave the nominally quiet second group alone when a real
                # onset is closer than four ticks to the shared boundary.
                self.pending = (0, 0.0)
            if self.active == "leave28":
                code, gain = self.pending
                self.pending = (code & ~self.avoid, gain)
            super().select(profile)
            groups = BANDS.get(self.active, ())
            for i, mask in enumerate(self.masks, start=(self.layers[0] - 16) // 4):
                if i in groups:
                    mask.copy_(self.mask)
                else:
                    mask.zero_()

    return Cue


class LayerTrial(TailTrial):
    methods = tuple(GROUPS)
    late = False
    compact = False

    def load(self, data, who):
        self.current = who.rsplit("-", 1)[1]
        return {"layers": {k: depths(k) for k in self.methods}}

    def prime(self, b, args):
        from phase3.graphs import streaming

        self.engine = streaming(args)
        cue = depth_type(self.late, compact=self.compact)(b.device)
        self.engine.interval_cue = cue
        cue.applied = self.applied
        cue.trace = Counter()
        self.engine.prime(b)
        if tuple(sorted(cue.encountered)) != tuple(cue.layers):
            raise RuntimeError("Incomplete graph capture")

    def verify(self):
        summary = super().verify()
        summary["layers"] = {k: depths(k) for k in self.methods}
        return summary


class LateTrial(LayerTrial):
    methods = tuple(LATE)
    late = True


class NewPhase(LayerTrial):
    def __init__(self, job):
        self.methods = CHECKS[job]
        super().__init__()
        self.compact = job == "cuethin"

    def configure(self, runner, arm):
        super().configure(runner, arm)
        if arm == "above28":
            cue = self.engine.interval_cue
            cue.regions = {**cue.regions, "mouthCue": cue.regions["aboveCue"]}

    def verify(self):
        return {
            **super().verify(),
            "bound": sorted(self.engine.interval_cue.encountered),
        }
