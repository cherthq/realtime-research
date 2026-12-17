"""Causal short actions on previously generated intervals, only in known silence.

Store the last observation on the renderer branch that produced it. Never
infer a caller's intent from an image, or use a label from the test trace.
"""

import math
from dataclasses import dataclass

# trigger, duration (16-tick intervals), text residual gain.
# None is periodic, positive is contingent on the previous measured gap.
RULES = {
    "pulse": (0.05, 1, 1.0),
    "dwell": (0.05, 3, 1.0),
    "taper": (0.05, 3, 0.50),
    "period": (None, 1, 1.0),
}
ARMS = ("balance", "nearRest", *RULES)
WARM = 6


@dataclass(frozen=True)
class Actuator:
    name: str
    remaining: int = 0
    bank: object = None

    def after(self, before, after, frames, locate, materialize):
        if after == 0 or after < WARM:
            return Actuator(self.name)
        if after != before + 1:
            raise ValueError("Expected consecutive quiet observations")
        if self.name == "nearRest" and after != WARM:
            return self
        rec = locate(frames[-1])
        if rec is None:
            return Actuator(self.name)
        x, y, width, gap = rec
        if not all(math.isfinite(z) for z in rec) or gap < 0:
            raise ValueError("Invalid normalized gap")
        if not (64 <= x < 448 and 128 <= y < 352 and 24 <= width <= 108):
            return Actuator(self.name)
        # Hold the continuous control fixed on its first closed-mouth sample.
        if self.name == "nearRest":
            if gap >= 0.055:
                return Actuator(self.name)
            return Actuator(self.name, 0, materialize((x, y, width)))
        threshold, duration, gain = RULES[self.name]
        activate = (after - WARM) % 8 == 0 if threshold is None else gap >= threshold
        rem = duration if activate else max(0, self.remaining - 1)
        if not rem:
            return Actuator(self.name)
        near = materialize((x, y, width))["nearRest"]
        return Actuator(self.name, rem, {self.name: near * gain})


if __name__ == "__main__":
    from phase3 import quiet_trial

    quiet_trial.main(feedback=Actuator, feedback_arms=ARMS)
