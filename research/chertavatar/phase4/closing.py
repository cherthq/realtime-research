"""Test whether a small extra quiet cue in mixed intervals improves closure.

Keep both occurrences of a real word. Change the denoiser's response to
conditioning only during the last partially quiet group. Never mask PCM.
"""

import numpy as np

from .natural_phase import Factor

# Purely quiet groups, spatial target for *additional* cue, extra gain.
SETTING = {
    "joint": ("joint0", None, 0),
    "cueLip": ("mouthCue", None, 0),
    "allQuiet": ("jointCue", None, 0),
    "edgeQuarter": ("mouthCue", "mouthCue", 0.25),
    "edgeHalf": ("mouthCue", "mouthCue", 0.50),
    "edgeAbove": ("mouthCue", "aboveCue", 0.25),
}


GUARDS = {
    "joint": "joint0",
    "cueLip": "mouthCue",
    "holdStart": "mouthCue",
    "holdAbove": "aboveCue",
    "wholeRest": "mouthCue",
}


def permit(method, profile, idle_code):
    if (
        method not in GUARDS
        or profile not in ("onset", "quiet", "speaking")
        or idle_code not in range(4)
    ):
        raise ValueError("Unknown word protection setting")
    if method == "joint" or not idle_code or profile == "quiet":
        return False
    if method == "cueLip":
        return True
    return profile == "speaking" and (method != "wholeRest" or idle_code == 3)


def endings(packet):
    """End of audible speech, not just an intermittent silent sample."""
    if packet.shape != (23, 1920) or packet.dtype != np.int16:
        raise ValueError("One 16-tick window plus seven lookahead ticks")
    power = np.square(packet.astype(np.float32)).mean(axis=1)
    quiet = power < 32768**2 * 10 ** (-48 / 10)
    voiced = power >= 32768**2 * 10 ** (-42 / 10)
    return tuple(
        bool(voiced[k - 8 : k - 2].any() and quiet[k - 2 : k + 7].all())
        for k in (8, 16)
    )


def cue_type(guard=False):
    from phase3.interval_cues import RegionCue

    class ClosingCue(RegionCue):
        """No extra projection, no new learned weights and the same graph mask."""

        extra = None
        treatment = None

        def prepare(self, arm, packet):
            if guard:
                self.stage(GUARDS[arm], packet)
                return self.pending[0].bit_count()
            policy, location, gain = SETTING[arm]
            self.stage(policy, packet)
            a, b = endings(packet)
            active = int(a) + 2 * int(b)
            if self.pending[0] & active:
                raise ValueError("Quiet and mixed classifications must be disjoint")
            if self.extra is not None:
                raise ValueError("Pending edge cue was not consumed")
            if location and active:
                self.extra = location, gain, active
            return int(a) + int(b)

        def select(self, profile):
            if guard and self.treatment is not None:
                code = self.pending[0]
                if permit(self.treatment, profile, code):
                    self.applied[self.treatment] += code.bit_count()
                else:
                    self.pending = (0, 0.0)
            super().select(profile)
            if self.extra is None:
                return
            key, gain, active = self.extra
            self.extra = None
            if profile != "quiet":
                gate = self.ones[active].view(1, 2, 1, 1)
                self.mask.add_(gate * self.regions[key], alpha=gain)
                self.applied[self.treatment] += active.bit_count()

    return ClosingCue


class Closing(Factor):
    methods = tuple(SETTING)
    guard = False

    def __init__(self):
        from collections import Counter

        super().__init__()
        self.admitted = Counter()
        self.applied = Counter()

    def observe(self, b):
        from phase3.lip_attention import LipAudio

        LipAudio(b).check_layout(b)

    def load(self, data, who):
        self.current = who.rsplit("-", 1)[1]
        return {"guards": GUARDS} if self.guard else {"edges": SETTING}

    def prime(self, b, args):
        from phase3.graphs import streaming

        self.engine = streaming(args)
        self.engine.interval_cue = cue_type(self.guard)(b.device)
        self.engine.interval_cue.applied = self.applied
        self.engine.prime(b)

    def configure(self, runner, arm):
        from phase3.lip_attention import location

        cues = self.engine.interval_cue
        if self.current not in self.slots:
            self.slots[self.current] = cues.materialize(location(self.current))
        cues.regions = self.slots[self.current]
        cues.treatment = arm

        def stage(pcm):
            self.admitted[arm] += cues.prepare(arm, pcm.reshape(23, -1))
            self.events[arm] += cues.pending[0].bit_count()

        self.attach(runner, arm, "joint", stage)

    def verify(self):
        return {
            **super().verify(),
            "admitted": dict(self.admitted),
            "applied": dict(self.applied),
        }


class WordGuard(Closing):
    """Prevent a listening cue while the primary prompt requests an onset."""

    methods = tuple(GUARDS)
    guard = True


TAIL = {
    "joint": "joint0",
    "tailFull": "mouthCue",
    "tailHalf": "mouthCue",
    "tailRamp": "mouthCue",
}


def quiet_tail(packet):
    """Consecutive quiet ticks before a latent boundary, measured in real PCM."""
    if packet.shape != (23, 1920) or packet.dtype != np.int16:
        raise ValueError("Expected one window and seven lookahead ticks")
    power = np.square(packet[:8].astype(np.float32)).mean(axis=1)
    return int(np.cumprod((power < (32768**2 * 10 ** (-48 / 10)))[::-1]).sum())


def release_gain(arm, profile, code, run):
    if (
        arm not in TAIL
        or profile not in ("quiet", "onset", "speaking")
        or code not in range(4)
        or run not in range(9)
    ):
        raise ValueError("Invalid cue state")
    if arm == "joint" or not code or profile == "quiet":
        return 0.0
    if profile == "speaking":
        return 1.0
    # In onset, never pull the first group towards another silent prompt.
    # Only a silent second group following a non-silent first is eligible.
    if code != 2:
        return 0.0
    return (
        1.0 if arm == "tailFull" else 0.5 if arm == "tailHalf" else min(run / 4.0, 1.0)
    )


def tail_type():
    from phase3.interval_cues import RegionCue

    class TailCue(RegionCue):
        treatment = None
        length = None

        def prepare(self, arm, packet):
            if self.length is not None:
                raise RuntimeError("Unconsumed release gate")
            self.stage(TAIL[arm], packet)
            self.length = quiet_tail(packet)
            return self.pending[0].bit_count()

        def select(self, profile):
            if self.treatment is not None:
                name = self.treatment
                code, nominal = self.pending
                if self.length is None or self.pending_name != TAIL[name]:
                    raise RuntimeError("Forgot to measure the current audio")
                value = release_gain(name, profile, code, self.length)
                if code and profile != "quiet":
                    self.trace[(name, profile, code, self.length, value)] += 1
                self.applied[name] += value * code.bit_count()
                self.pending = code, nominal * value
                self.length = None
            super().select(profile)

    return TailCue


class TailTrial(Closing):
    methods = tuple(TAIL)

    def load(self, data, who):
        self.current = who.rsplit("-", 1)[1]
        return {"tail": TAIL}

    def prime(self, b, args):
        from collections import Counter

        from phase3.graphs import streaming

        self.engine = streaming(args)
        cue = tail_type()(b.device)
        self.engine.interval_cue = cue
        cue.applied = self.applied
        cue.trace = Counter()
        self.engine.prime(b)

    def verify(self):
        z = super().verify()
        z["schedule"] = [
            (*k, v) for k, v in sorted(self.engine.interval_cue.trace.items())
        ]
        return z
