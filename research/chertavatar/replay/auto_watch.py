"""Causal history choice for the next block only. No renderer dependency."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Watch:
    anchor: object = None
    level: float = 0.0
    age: int = 0

    def step(self, y, quiet, current, previous, arm):
        """A fresh window of exact digital silence owns its own stable history."""
        if arm not in ("control", "early", "stable"):
            raise ValueError(arm)
        if not quiet:
            return Watch(), current, False
        y = np.asarray(y, dtype=float)
        if y.shape != (32,) or not np.isfinite(y).all():
            raise ValueError("invalid brightness")
        head, tail = float(y[:4].mean()), float(y[-2:].mean())
        sharp = head - tail > 5
        if arm == "control":
            return Watch(), current, False
        if arm == "early":
            return Watch(), previous if sharp else current, sharp
        ref = self if self.anchor is not None else Watch(previous, head, 0)
        if sharp or tail < 0.90 * ref.level:
            return ref, ref.anchor, True
        age = ref.age + 1
        if age >= 4 and abs(tail - head) <= 2 and tail >= 0.97 * ref.level:
            return Watch(current, 0.875 * ref.level + 0.125 * tail, 0), current, False
        return Watch(ref.anchor, ref.level, age), current, False
