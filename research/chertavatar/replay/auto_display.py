"""Post-decode tone stabilization for static scenes. Never touch model state."""

import math

import cv2
import numpy as np


class Stabilizer:
    """One per stream. Reset on a new scene. Fail open for extreme changes."""

    def __init__(self, *, smooth=False):
        self.smooth = smooth
        self.ref = None
        self.offset = 0.0
        self.level = 0
        self.extreme = False
        x = np.arange(256, dtype=np.float32)
        edge = np.minimum(1, np.minimum(x, 255 - x) / 42)
        self.tables = np.rint(
            x[None] + np.arange(-18, 19)[:, None] * edge[None]
        ).astype(np.uint8)

        if smooth:
            bell = 4 * x * (255 - x) / (255**2)
            self.tables = np.rint(
                x[None] + np.arange(-144, 145)[:, None] * bell[None] / 8.0
            ).astype(np.uint8)

    def __call__(self, frame, dt):
        assert (
            frame.dtype == np.uint8
            and frame.ndim == 3
            and frame.shape[2] == 3
            and dt > 0
        )
        gray = cv2.cvtColor(
            cv2.resize(frame, (64, 48), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_RGB2GRAY,
        )
        level = float(gray.mean())
        if self.ref is None:
            if level < 32 or level > 223:
                return frame
            self.ref = level
        delta = self.ref - level
        self.extreme = abs(delta) > 42
        if self.extreme:
            self.offset = 0.0
            self.level = 0
            return frame
        desired = math.copysign(min(max(0.0, abs(delta) - 1.5), 18.0), delta)
        step = (desired - self.offset) * (1 - math.exp(-dt / 0.7))
        self.offset += max(-dt * 12, min(dt * 12, step))
        if self.smooth:
            confidence = min(1.0, max(0.0, (42 - abs(delta)) / 12))
            index = round(self.offset * confidence * 8)
            self.level = index / 8.0
            return cv2.LUT(frame, self.tables[index + 144]) if index else frame
        if abs(self.level - self.offset) > 0.75:
            self.level = round(self.offset)
        return cv2.LUT(frame, self.tables[self.level + 18]) if self.level else frame
