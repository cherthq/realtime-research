"""Arrival-limited speech conditioning at the remaining solver evaluations."""

import math

import numpy as np

from .sequence import FS

# Number of additional 40 ms chunks known at the initial dispatch.
CONTEXTS = {
    "plain": 7,
    "check": 7,
    "fixed3": 3,
    "fixed0": 0,
    "once3": 3,
    "flow3": 3,
    "flow0": 0,
    "burst0": 0,
    "stall0": 0,
    "front3": 3,
    "front0": 0,
}


def initial(name, side):
    if name == "expand":
        if side != 0:
            raise ValueError("Only a front packet has room beyond 23 ticks")
        return 7
    n = CONTEXTS[name]
    if side not in (0, 16):
        raise ValueError("Expected prefix or continuation")
    if side and name in ("front3", "front0"):
        return 7
    return n


class Arrivals:
    """Left-closed prefix and one newly complete tick every 40 ms.

    The renderer is handed only a copy through the currently available
    boundary. The diagnostic takes no wait to collect more context.
    """

    def __init__(self, name, side, read):
        self.name = name
        self.side = side
        self.read = read
        self.first = initial(name, side)
        self.got = self.first
        self.offsets = []
        self.elapsed = []

    def packet(self):
        x = self.read(16 + self.got)
        if x.dtype != np.int16 or x.shape != ((16 + self.got) * FS,):
            raise ValueError("Incomplete PCM")
        return x.copy()

    def offer(self, step, ms):
        if step != len(self.offsets) or not 0 <= step <= 3:
            raise ValueError("Broken order")
        if not math.isfinite(ms) or ms < 0 or self.elapsed and ms < self.elapsed[-1]:
            raise ValueError("Clock moved backwards")
        released = math.floor(ms / 40)
        if self.name == "burst0":
            # All three adjacent 40 ms chunks are withheld until the third.
            released = 3 * math.floor(ms / 120)
        if self.name == "stall0" and ms < 240:
            # Hold the first six chunks. The first available update can
            # catch up fully, without exposing unfinished source chunks.
            released = 0
        target = min(23 if self.name == "expand" else 7, self.first + released)
        former = self.got
        if self.name == "once3":
            if step == (1 if not self.side else 3):
                self.got = target
        elif self.name in (
            "flow3",
            "flow0",
            "front3",
            "front0",
            "burst0",
            "stall0",
            "expand",
        ):
            self.got = target
        if self.got > target:
            raise RuntimeError("Read unreceived sound")
        self.offsets.append(self.got)
        self.elapsed.append(ms)
        return self.got > former or self.name == "check"
