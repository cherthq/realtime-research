"""Separate arrived audio, available GPU time and delivery on the VM clock."""

import itertools
from collections import deque
from dataclasses import dataclass, field

from realtime.contracts import FRAME_SAMPLES as FS


@dataclass
class ArrivalTimes:
    """Readiness of the first packet, observed when PCM arrives, not on polling."""

    epoch: int = -1
    times: dict = field(default_factory=dict)
    attempts: deque = field(default_factory=lambda: deque(maxlen=32))

    def observe(self, buffer, now):
        if self.epoch != buffer.epoch:
            self.times.clear()
            self.epoch = buffer.epoch
        if buffer.position or not len(buffer.samples):
            return
        for ticks in (8, 11, 15, 16, 19, 23, 32, 39):
            if not buffer.receiving or len(buffer.samples) >= ticks * FS:
                self.times.setdefault(ticks, now)

    def request(self, audio, at):
        ticks = (len(audio.pcm) + len(audio.lookahead)) // FS
        ready = self.times.get(ticks) if self.epoch == audio.epoch else None
        if audio.response_id != "idle":
            self.attempts.append((audio.epoch, audio.sample_start, at, ready))

    def lookup(self, audio, at):
        return next(
            (
                ready
                for e, s, t, ready in reversed(self.attempts)
                if (e, s, t) == (audio.epoch, audio.sample_start, at)
            ),
            None,
        )


def stages(
    *, end, voice, available, requested, compute, encoded, delivered, start, audible
):
    """Return additive, non-overlapping stages or no partition for an overlap."""
    marks = (
        end,
        voice,
        available,
        requested,
        requested + compute,
        encoded,
        delivered,
        start,
        audible,
    )
    if available is None or any(a > b + 1e-6 for a, b in itertools.pairwise(marks)):
        return None
    labels = (
        "voice",
        "context",
        "slot",
        "render",
        "overhead",
        "hold",
        "queue",
        "leading",
    )
    return {
        name: 1000 * (b - a)
        for name, a, b in zip(labels, marks[:-1], marks[1:], strict=True)
    }
