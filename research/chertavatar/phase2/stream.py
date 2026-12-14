"""Commit paired media only at playback deadlines in the private playground.

All offsets use 48 kHz samples. GPU snapshots never cross the owner thread.
A new branch can win only if its parent is still on the unpublished timeline.
"""

import asyncio
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from itertools import count

import numpy as np
from realtime.continuous import ContinuousBatch, ContinuousRunner
from realtime.contracts import FRAME_SAMPLES as FS
from realtime.contracts import SAMPLE_RATE as RATE
from realtime.contracts import AudioChunk

from . import WINDOWS, RenderAborted

STEP = 16
FIRST = 25
MAX_PENDING = 4
# From the 32-phase virtual scan. Account for encoding, receipt granularity
# and moderate transit delay even when the warmed GPU gets faster.
ACTIVE_RESERVE = 0.30
REPLACE_RESERVE = 0.14


@dataclass(frozen=True)
class Edge:
    token: int
    position: int


@dataclass(frozen=True)
class Request:
    session: object
    parent: Edge
    children: tuple[Edge, ...]
    retain: tuple[Edge, ...]
    stop: threading.Event | None = None


@dataclass(frozen=True)
class Pending:
    end: Edge
    item: ContinuousBatch
    requested: float
    ready: float


def ready(buffer, required):
    return bool(len(buffer.samples)) and (
        not buffer.receiving or len(buffer.samples) >= required
    )


def preview(buffer, edge, look, speak):
    """Read without consuming, so a losing branch cannot eat the next word."""
    n = (STEP if edge.position else FIRST) * FS
    future = (look if edge.position else 7) * FS
    audible = min(len(buffer.samples), n) if speak else 0
    data = np.zeros(n + future, dtype=np.int16)
    if speak:
        if not ready(buffer, n + future):
            raise ValueError("Incomplete audio")
        observed = buffer.samples[: n + future]
        data[: len(observed)] = observed
    return (
        AudioChunk(
            buffer.response_id if speak else "idle",
            buffer.epoch,
            edge.position,
            data[:n],
            n,
            data[n:],
        ),
        buffer.position,
        audible,
    )


class InterruptibleRunner(ContinuousRunner):
    """One speculative branch, one irreversible send frontier and one playhead."""

    def __init__(self, worker):
        super().__init__(worker)
        self.look = WINDOWS[worker.mode]
        self.session = object()
        self.serial = count(1)
        self.sent = Edge(0, 0)
        self.queue = deque()
        self.changed = asyncio.Event()
        self.stats = Counter()
        self.events = deque(maxlen=256)
        self.compute_ema = 0.56
        self.active_reserve = ACTIVE_RESERVE
        self.replace_reserve = REPLACE_RESERVE
        self.allow_replacement = True
        self.preempt = True
        self.inflight = None

    def _edges(self):
        return [self.sent, *(packet.end for packet in self.queue)]

    def _log(self, event, **fields):
        self.events.append(
            {
                "event": event,
                "time": time.monotonic(),
                "sent": self.sent.position,
                "played": self.published,
                "epoch": self.worker.buffer.epoch,
                **fields,
            }
        )
        self.stats[event] += 1

    def _pop(self, packet):
        if packet.item.speech_samples:
            epoch = packet.item.batch.audio.epoch
            self.pending_speech[epoch] -= 1
            if not self.pending_speech[epoch]:
                del self.pending_speech[epoch]

    def _truncate(self, edge):
        if edge not in self._edges():
            raise ValueError("Cannot replace committed output")
        removed = 0
        while self.queue and self.queue[-1].end != edge:
            old = self.queue.pop()
            self._pop(old)
            removed += len(old.item.batch.frames)
        self.timeline.position = edge.position
        self.changed.set()
        return removed

    def cancel(self):
        # Already handed-off media belongs to the receiver. Trim the first
        # uncommitted speech packet *and its descendants*, even idle ones.
        parent = self.sent
        for packet in self.queue:
            if self.stale(packet):
                self._log("cancelled", ticks=self._truncate(parent))
                self.worker.generation_ready.set()
                break
            parent = packet.end
        self._stop_obsolete()

    def _stop_obsolete(self):
        req = self.inflight
        if req is None or req.stop is None or req.stop.is_set():
            return
        w = self.worker
        lost = req.parent not in self._edges()
        if lost or (
            w.generating_epoch is not None and w.generating_epoch != w.buffer.epoch
        ):
            req.stop.set()
            self._log("abort_requested", lost_parent=lost)

    def stale(self, packet):
        return (
            packet.item.speech_samples
            and packet.item.batch.audio.epoch != self.worker.buffer.epoch
        )

    def _plan(self):
        w = self.worker
        b = w.buffer
        end = self._edges()[-1]
        if not self.sent.position and end.position:
            return None
        lead = (end.position - self.published) / RATE
        need = (STEP + self.look if end.position else FIRST + 7) * FS
        if ready(b, need):
            if self.allow_replacement and not b.position and end.position:
                # Skip only untouched listening output. Never displace a valid
                # spoken packet even if a provider has changed segmentation.
                minimum = self.published + round(
                    (self.compute_ema + self.replace_reserve) * RATE
                )
                after = max(
                    (i + 1 for i, p in enumerate(self.queue) if p.item.speech_samples),
                    default=0,
                )
                choices = self._edges()[after:]
                for edge in choices[:-1]:
                    if edge.position and edge.position >= minimum:
                        return edge, True
            if len(self.queue) < MAX_PENDING and lead <= 1.45:
                return end, True
        elif not (b.receiving and b.position):
            # Keep the GPU available while the provider is collecting audio.
            limit = self.compute_ema + (self.active_reserve if b.active else 0.54)
            if len(self.queue) <= MAX_PENDING - 2 and lead <= limit:
                return end, False
        return None

    def _request(self, parent, audio, speech):
        paired = (
            not speech
            and parent.position > 0
            and (parent.position // FS - FIRST) % 32 == 0
        )
        children = [Edge(next(self.serial), parent.position + audio.valid_samples)]
        if paired:
            children.append(Edge(next(self.serial), children[0].position + STEP * FS))
        return Request(
            self.session,
            parent,
            tuple(children),
            tuple(self._edges()),
            threading.Event() if self.preempt else None,
        )

    async def generate(self):
        w = self.worker
        try:
            while not w.closed and not w.error:
                w.generation_ready.clear()
                self.cancel()
                plan = self._plan()
                if plan is None:
                    await w.generation_ready.wait()
                    continue
                parent, speak = plan
                audio, offset, speech = preview(w.buffer, parent, self.look, speak)
                request = self._request(parent, audio, speech)
                w.generating_epoch = audio.epoch if speech else None
                begin = time.monotonic()
                w.arrivals.request(audio, begin)
                self.inflight = request
                try:
                    parts = await w.render(
                        audio,
                        w.mode,
                        parent.position == 0,
                        speak and not offset,
                        0,
                        request,
                    )
                except RenderAborted:
                    if request.stop is None or not request.stop.is_set():
                        raise
                    elapsed = time.monotonic() - begin
                    self.roundtrip_seconds += elapsed
                    self._log("aborted", duration_ms=elapsed * 1000)
                    continue
                finally:
                    self.inflight = None
                    w.generating_epoch = None
                stop = time.monotonic()
                self.roundtrip_seconds += stop - begin
                if len(parts) != len(request.children):
                    raise RuntimeError("Incomplete branch")
                if parent.position >= 57 * FS:
                    self.compute_ema = 0.8 * self.compute_ema + 0.2 * min(
                        0.8, stop - begin
                    )
                w.generated_frames += sum(len(part.frames) for part in parts)
                # A speculative idle pair is produced by a single timed evaluation.
                w.generation_seconds += parts[0].compute_seconds
                self.cancel()
                if speech and audio.epoch != w.buffer.epoch:
                    self._log("stale_render")
                    continue
                if parent not in self._edges():
                    # Missed deadline. Old packet was already sent. No samples
                    # have been consumed and the old branch still owns its state.
                    self._log("late_branch")
                    continue
                if speech:
                    if w.buffer.position != offset or not np.array_equal(
                        w.buffer.samples[:speech], audio.pcm[:speech]
                    ):
                        raise RuntimeError("PCM changed within an epoch")
                    w.buffer.samples = w.buffer.samples[speech:]
                    w.buffer.position += speech
                    self.pending_speech[audio.epoch] += 1
                    if not offset:
                        w.first_chunk_started_at = begin
                        w.first_chunk_decoded_at = stop
                removed = self._truncate(parent)
                if removed:
                    self._log("replaced", ticks=removed, at=parent.position)
                for child, batch in zip(request.children, parts, strict=True):
                    n = len(batch.frames) * FS
                    if (
                        batch.audio.sample_start != self.timeline.position
                        or batch.audio.valid_samples != n
                        or child.position != self.timeline.position + n
                    ):
                        raise RuntimeError("Broken render timeline")
                    item = ContinuousBatch(batch, offset, speech)
                    self.queue.append(Pending(child, item, begin, stop))
                    self.timeline.position = child.position
                assert len(self.queue) <= MAX_PENDING
                self.changed.set()
        finally:
            w.generating_epoch = None

    async def publish(self):
        w = self.worker
        previous = None
        while not w.closed and not w.error:
            self.changed.clear()
            self.cancel()
            if not self.queue:
                await self.changed.wait()
                continue
            packet = self.queue[0]
            item = packet.item
            a = item.batch.audio
            encoded, pixels = await asyncio.to_thread(
                w.encode, item, previous, w.h264, w.mode
            )
            encoded_at = time.monotonic()
            # Encode before the deadline. The packet may still be replaced until
            # the actual send. GPU generation proceeds independently.
            while self.queue and self.queue[0] is packet and not self.stale(packet):
                if a.sample_start - self.published <= 4 * FS:
                    break
                self.changed.clear()
                await self.changed.wait()
            if not self.queue or self.queue[0] is not packet or self.stale(packet):
                continue
            if w.sent * FS != a.sample_start:
                raise RuntimeError("Noncontiguous publish")
            self.queue.popleft()
            self._pop(packet)
            previous = pixels
            self.sent = packet.end
            self._stop_obsolete()
            w.sent = packet.end.position // FS
            if item.speech_samples:
                w.unplayed.append(
                    (a.sample_start // FS, item.response_start, item.speech_samples)
                )
                w.transcripts.published(
                    a.epoch, item.response_start + item.speech_samples
                )
                self._log(
                    "sent_speech",
                    response_start=item.response_start,
                    rendered=packet.ready,
                    encoded=encoded_at,
                    requested=packet.requested,
                    samples=item.speech_samples,
                )
            w.generation_ready.set()
            w.encoded_at = encoded_at
            await w.deliver(item, encoded, packet.requested)
