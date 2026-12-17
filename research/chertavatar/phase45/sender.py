"""Offline scheduler experiment. Never manufacture a playback acknowledgment.

Expose the sender a limited interval early while a metered receiver appears
to be making progress. A received, uncancellable packet may still be audible
after interruption. Measure that exposure rather than hiding it in latency.
"""

import time
from dataclasses import dataclass

from .sequence import FS


@dataclass
class Progress:
    at: float | None = None
    tick: int = 0
    valid: int = 0
    allows: int = 0
    receipts: tuple = ()
    blocked: int | None = None

    def completed(self, epoch, elapsed, lead):
        if elapsed > lead + 1e-6:
            # Any continuation handed off after an unexpectedly long send
            # must wait for fresh receiver credit for the rest of this turn.
            self.blocked = epoch

    def observe(self, tick, now, underrun):
        if underrun or tick < self.tick:
            self.valid = 0
            self.at = None
        if tick <= self.tick and self.at is not None:
            return
        if self.at is not None:
            dt = now - self.at
            good = (
                1 <= tick - self.tick <= 4
                and 0 < dt <= 0.141
                and abs(dt - 0.04 * (tick - self.tick)) <= 0.045
            )
            self.valid = min(self.valid + 1, 5) if good else 0
        if not self.valid:
            self.receipts = ()
        self.receipts = (*self.receipts[-5:], (tick, now))
        self.tick = tick
        self.at = now

    def stable(self, now):
        # This class only observes send slack. It does not license a
        # shorter, partially padded prefix in the planner.
        return True

    def wait(self, now, left, end, lead, *, floor=True):
        if (
            self.at is None
            or self.valid < 3
            or not 0 <= now - self.at <= 0.125
            or end <= 0
            or not 0 < left <= 7
        ):
            return None
        wait = max(0.0, end - now - lead)
        if floor:
            # A floor-rounded tick can underestimate the played interval by
            # almost 40 ms. Retain only corroborated lower bounds and reset
            # them at any progress break.
            source = self.receipts if floor == "recent" else ((self.tick, self.at),)
            remaining = min(
                0.04 * (left + self.tick - k) - (now - stamp) for k, stamp in source
            )
            wait = max(wait, remaining - lead)
        if now + wait - self.at > 0.125:
            return None
        if wait <= 0.000001:
            self.allows += 1
        return wait


def attach(r, lead, limit, *, floor=True, breaker=False):
    if not 0 < lead <= limit <= 0.16 or r.max_listen or r.receipt_gate is not None:
        raise ValueError("Expected direct receiver")
    clock = Progress()
    r.receipt_gate = clock
    r.deadline_guard = True
    old = r._send_wait
    if breaker:
        deliver = r.worker.deliver

        async def watched(item, *args):
            at = time.monotonic()
            response = await deliver(item, *args)
            if item.speech_samples:
                clock.completed(item.batch.audio.epoch, time.monotonic() - at, limit)
            return response

        r.worker.deliver = watched

    def send(item):
        ans = old(item)
        if ans is not None:
            return ans
        a = item.batch.audio
        if (
            not item.speech_samples
            or not item.response_start
            or r.sent_speech_epoch != a.epoch
            or a.epoch == clock.blocked
        ):
            return None
        return clock.wait(
            time.monotonic(),
            (a.sample_start - r.published) / FS,
            r.earliest_play,
            lead,
            floor=floor,
        )

    r._send_wait = send
    return clock
