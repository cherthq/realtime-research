"""Bound microphone catch-up without dropping or changing caller samples."""

import asyncio
from collections import deque
import time


class AudioInputPacer:
    # Normal microphone capture is 1x. A small catch-up allowance recovers jitter
    # without exhausting the provider's observed 1.2x input-rate limit. Unused
    # time buys at most 40 ms, never a large burst after a socket/event-loop stall.
    SPEED = 1.05
    BURST_SECONDS = 0.04

    def __init__(self, rate, *, clock=None, sleep=None):
        self.rate = rate
        self.clock = clock or time.monotonic
        self.sleep = sleep or asyncio.sleep
        self.updated = self.clock()
        self.credit = self.BURST_SECONDS
        self.wait_seconds = 0.0
        self.max_wait_seconds = 0.0
        self.sent = deque()
        self.window_samples = 0
        self.peak_window_samples = 0
        self.last_sent = None
        self.max_send_gap_seconds = 0.0

    async def wait(self, samples):
        duration = samples / self.rate
        if not 0 < duration <= self.BURST_SECONDS:
            raise ValueError("Input audio must be split into bounded packets")
        started = self.clock()
        while True:
            now = self.clock()
            self.credit = min(
                self.BURST_SECONDS,
                self.credit + max(0, now - self.updated) * self.SPEED,
            )
            self.updated = now
            if self.credit + 1e-9 >= duration:
                self.credit = max(0, self.credit - duration)
                waited = now - started
                self.wait_seconds += waited
                self.max_wait_seconds = max(self.max_wait_seconds, waited)
                return
            await self.sleep((duration - self.credit) / self.SPEED)

    def record_send(self, samples):
        """Scalar socket-completion telemetry; contains no PCM or transcript."""
        now = self.clock()
        if self.last_sent is not None:
            self.max_send_gap_seconds = max(
                self.max_send_gap_seconds, now - self.last_sent
            )
        self.last_sent = now
        while self.sent and self.sent[0][0] <= now - 1:
            self.window_samples -= self.sent.popleft()[1]
        self.sent.append((now, samples))
        self.window_samples += samples
        self.peak_window_samples = max(self.peak_window_samples, self.window_samples)

    def diagnostics(self):
        return dict(
            max_catchup_rate=self.SPEED,
            max_burst_ms=round(self.BURST_SECONDS * 1000),
            total_pacing_wait_ms=round(self.wait_seconds * 1000),
            max_pacing_wait_ms=round(self.max_wait_seconds * 1000),
            peak_audio_sent_in_one_second_ms=round(
                self.peak_window_samples / self.rate * 1000
            ),
            max_send_gap_ms=round(self.max_send_gap_seconds * 1000),
        )
