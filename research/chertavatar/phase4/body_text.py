"""Separate torso conditioning from onset and listening prompts in the active half."""

from collections import Counter

from .observed import LAYERS, Observed

METHODS = ("joint", "talkBody", "talkAbove", "talkFlat", "talkQuiet", "talkOnset")


def route(name, profile, masks):
    if profile not in ("quiet", "speaking", "onset") or name not in METHODS:
        raise ValueError("Unexpected text condition")
    if (
        name == "joint"
        or profile == "speaking"
        or name == "talkQuiet"
        and profile != "quiet"
        or name == "talkOnset"
        and profile != "onset"
    ):
        return None
    body, above = masks
    if name == "talkFlat":
        return body.mean().expand_as(body)
    return above if name == "talkAbove" else body


def local_class():
    from phase3.interval_cues import SPATIAL, IntervalCue

    class Local(IntervalCue):
        layers = LAYERS

        def __init__(self, device):
            super().__init__(device)
            self.mask = self.mask.expand(1, 2, SPATIAL, 1).contiguous()
            self.arm = "joint"
            self.maps = None
            self.calls = Counter()

        def projected(self, bank, offset):
            return bank.source["speaking"][offset]

        def select(self, profile):
            w = route(self.arm, profile, self.maps)
            if w is None:
                self.mask.zero_()
            else:
                self.mask.copy_(w.reshape(1, 1, SPATIAL, 1))
            if self.maps is not None:
                self.calls[self.arm, profile] += 1

    return Local


class LocalTrial(Observed):
    methods = METHODS

    def prime(self, b, args):
        from phase3.graphs import streaming

        self.engine = streaming(args)
        self.hook = self.engine.interval_cue = local_class()(b.device)
        self.engine.prime(b)

    def configure(self, runner, arm):
        self.hook.maps = self.maps
        self.hook.arm = arm
        self.hits[arm] += 1

    def verify(self):
        profiles = ("quiet", "onset", "speaking")
        plays = {arm: [self.hook.calls[arm, k] for k in profiles] for arm in METHODS}
        if (
            any(min(counts) <= 0 or sum(counts) != 322 for counts in plays.values())
            or len({tuple(counts) for counts in plays.values()}) != 1
        ):
            raise ValueError("Different text profile schedule or missing activation")
        return {**super().verify(), "plays": plays}
