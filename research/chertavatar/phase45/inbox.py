"""The active GPU packet can pick up newly received, immutable PCM.

The call event loop is the sole reader of the live input buffer. The GPU
thread gets at most seven updates through a per-request mailbox. Readiness
is determined by actual arrivals. There is no 1x rate assumption, blocking
wait, playback padding or consumption of the upcoming packet.
"""

import asyncio
import queue
import time
from dataclasses import replace

import numpy as np

from .sequence import FS


class Inbox:
    def __init__(self, audio, position):
        if audio.pcm.shape != (16 * FS,) or len(audio.lookahead) != 0:
            raise ValueError("Inbox requires a zero-lookahead half")
        self.prefix = audio.pcm.copy()
        self.position = position
        self.epoch = audio.epoch
        self.response = audio.response_id
        self.start = audio.sample_start
        self.q = queue.SimpleQueue()
        self.pushed = 0
        self.expired = False

    def observe(self, source):
        if self.expired or self.pushed == 7:
            return
        if (
            source.epoch != self.epoch
            or source.response_id != self.response
            or source.position != self.position
        ):
            self.expired = True
            return
        a = source.samples
        n = min(7, len(a) // FS - 16)
        if n <= self.pushed:
            return
        if not np.array_equal(a[: 16 * FS], self.prefix):
            raise ValueError("A prior packet no longer owns the queue head")
        fresh = a[: (16 + n) * FS].copy()
        self.pushed = n
        self.q.put((n, fresh, time.monotonic()))


class Receipt:
    name = "receipt0"

    def __init__(self, inbox, side):
        if side not in (0, 16):
            raise ValueError("Expected two halves")
        self.side = side
        self.box = inbox
        self.got = 0
        self.pcm = inbox.prefix
        self.offsets = []
        self.elapsed = []
        self.copied = None
        self.seen = []

    def packet(self):
        return self.pcm

    def offer(self, step, ms):
        if step != len(self.offsets) or not 0 <= step <= 3:
            raise ValueError("Broken solver order")
        before = self.got
        if step:
            while True:
                try:
                    self.got, self.pcm, self.copied = self.box.q.get_nowait()
                except queue.Empty:
                    break
        now = time.monotonic()
        if self.copied is not None and self.copied > now:
            raise ValueError("Receipt came from the future")
        self.seen.append(None if self.copied is None else (now - self.copied) * 1000)
        self.offsets.append(self.got)
        self.elapsed.append(ms)
        return before != self.got


def filter_side(runner, margin):
    """Use the real next samples at encode time, never delay or extend playback.

    Rendering needs no right context. An outgoing FIR filter can already
    have half a millisecond available by the time rendering has finished.
    Only the encoder receives these samples. No new speech is committed.
    """
    w = runner.worker
    forward = w.render

    async def render(audio, *args):
        if audio is None or not audio.sample_start or audio.response_id == "idle":
            return await forward(audio, *args)
        head = w.buffer.position
        outputs = await forward(audio, *args)
        b = w.buffer
        if (
            b.epoch != audio.epoch
            or b.position != head
            or b.response_id != audio.response_id
        ):
            return outputs
        (out,) = outputs
        n = len(audio.pcm)
        if len(audio.lookahead) or n != 16 * FS or margin <= 0:
            raise ValueError("Filter needs a zero-lookahead speech packet")
        if not np.array_equal(audio.pcm[: min(n, len(b.samples))], b.samples[:n]):
            raise RuntimeError("Stale resampler context")
        right = b.samples[n : n + margin].copy()
        if b.receiving and len(right) < margin:
            runner.stats["short_filter"] += 1
        else:
            runner.stats["ready_filter"] += 1
        return (replace(out, audio=replace(out.audio, lookahead=right)),)

    w.render = render


def attach(runner, owner):
    """Create one mailbox per actual speech render, including retries."""
    w = runner.worker
    forward = w.render
    loop = asyncio.get_running_loop()

    async def render(audio, *rest):
        if audio is None or not audio.sample_start or audio.response_id == "idle":
            return await forward(audio, *rest)
        if owner.live is not None:
            raise RuntimeError("Concurrent GPU invocations")
        box = Inbox(audio, w.buffer.position)
        owner.live = box
        timer = None
        issues = []

        def refresh():
            nonlocal timer
            try:
                box.observe(w.buffer)
                if not box.expired and box.pushed < 7:
                    timer = loop.call_later(0.010, refresh)
            except (AttributeError, ValueError, RuntimeError, TypeError) as e:
                issues.append(e)

        refresh()
        try:
            result = await forward(audio, *rest)
            if issues:
                raise issues[0]
            return result
        finally:
            if timer:
                timer.cancel()
            owner.live = None

    w.render = render
