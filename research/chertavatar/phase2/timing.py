"""Separate arrived audio, available GPU time and delivery on the VM clock."""

import asyncio
import itertools
import time
from collections import deque
from dataclasses import dataclass, field

from realtime.contracts import FRAME_SAMPLES as FS


class CutClock:
    """Wake an audio feeder even if playout begins during a packet gap."""

    def __init__(self):
        self.announced = asyncio.Event()
        self.onset = None

    def audible_at(self, onset):
        if self.onset is None:
            self.onset = onset
            self.announced.set()

    async def cut_before(self, delivery, cut_ms):
        if cut_ms is not None:
            if self.onset is None:
                try:
                    async with asyncio.timeout(max(0, delivery - time.monotonic())):
                        await self.announced.wait()
                except TimeoutError:
                    pass
            if self.onset is not None:
                deadline = self.onset + cut_ms / 1000
                if deadline <= max(delivery, time.monotonic()):
                    await asyncio.sleep(max(0, deadline - time.monotonic()))
                    return True
        await asyncio.sleep(max(0, delivery - time.monotonic()))
        # Never inject an extra packet after a delayed loop wake-up.
        return (
            cut_ms is not None
            and self.onset is not None
            and self.onset + cut_ms / 1000 <= time.monotonic()
        )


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
        for ticks in (1, 8, 11, *range(15, 24), 32, 39):
            if not buffer.receiving or len(buffer.samples) >= ticks * FS:
                self.times.setdefault(ticks, now)

    def request(self, audio, at, listen=0):
        ticks = (len(audio.pcm) + len(audio.lookahead)) // FS - listen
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
