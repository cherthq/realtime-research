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
class Paired(ContinuousBatch):
    # Optional real listening time *before* response sample zero.
    speech_offset: int = 0

    def speech_at(self, frame, epoch):
        offset = frame * FS - self.speech_offset
        return self.batch.audio.epoch == epoch and 0 <= offset < self.speech_samples


@dataclass(frozen=True)
class Request:
    session: object
    parent: Edge
    children: tuple[Edge, ...]
    retain: tuple[Edge, ...]
    stop: threading.Event | None = None
    listening_cues: bool = False
    revisable_tail: bool = False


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


def preview(buffer, edge, look, speak, listen=0):
    """Read without consuming, so a losing branch cannot eat the next word."""
    n = (STEP if edge.position else FIRST) * FS
    future = (look if edge.position else 7) * FS
    if listen and (
        not speak
        or not edge.position
        or buffer.position
        or not 1 <= listen <= STEP // 2
    ):
        raise ValueError("Only the first speech packet can begin with listening")
    offset = listen * FS
    audible = min(len(buffer.samples), n - offset) if speak else 0
    data = np.zeros(n + future, dtype=np.int16)
    if speak:
        if not ready(buffer, n + future - offset):
            raise ValueError("Incomplete audio")
        observed = buffer.samples[: n + future - offset]
        data[offset : offset + len(observed)] = observed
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
        # Offline cache experiments can distinguish a hit from the service
        # time needed on the next (live) miss. The normal estimator is unchanged.
        self.service_sample = None
        # Optional receipt-aware cost model, only for serialized replay.
        # The regular worker and playground keep the original joint EMA.
        self.forecast = None
        self.receipt_gate = None
        self.encoder_lead = None  # Optional offline admission for idle encodes.
        self.split_video = None  # Sender experiment. No default wire change.
        self.optional_encoder = None  # Only the offline same-response replay.
        self.active_reserve = ACTIVE_RESERVE
        self.replace_reserve = REPLACE_RESERVE
        self.allow_replacement = True
        self.preempt = True
        # The offset experiment is enabled explicitly by the replay driver.
        self.max_listen = 0
        self.listening_cues = False
        self.inflight = None
        # Optional experiment, disabled even in the interactive checkpoint modes.
        self.prepare_idle = False
        self.sent_speech_epoch = None
        # The offline simulator varies this reserve. Live trials keep four.
        self.continuation_lead = 4
        self.deadline_guard = False
        self.earliest_play = 0.0

    def _edges(self):
        return [self.sent, *(packet.end for packet in self.queue)]

    def _first_cost(self, edge, reserve, listen=0):
        if self.receipt_gate is not None and not self.receipt_gate.stable(
            time.monotonic()
        ):
            # Do not attempt a partial first word on stale progress.
            return float("inf") if listen else self.compute_ema + self.replace_reserve
        if self.forecast is None:
            return self.compute_ema + reserve
        source = self.worker.buffer
        return self.forecast(
            edge.position // FS,
            self.compute_ema,
            reserve,
            len(source.samples) / RATE,
            source.receiving,
            listen,
        )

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

    def _can_prepare_idle(self):
        """Spend slack on a silent sibling only with real speech already covered."""
        return (
            self.prepare_idle
            and self.preempt
            and self.sent_speech_epoch == self.worker.buffer.epoch
            and bool(self.queue)
            and self.queue[0].item.speech_samples > 0
            and self.sent.position - self.published >= 7 * FS
        )

    def _send_wait(self, item):
        """Return seconds to wait or None when another receipt is mandatory."""
        left = item.batch.audio.sample_start - self.published
        # A first word, a change of response and a return to listening always
        # keep the normal reserve. Adjust only already-encoded continuations.
        continuation = (
            item.speech_samples
            and item.response_start
            and self.sent_speech_epoch == item.batch.audio.epoch
        )
        if continuation and not self.deadline_guard:
            return 0.0 if left <= self.continuation_lead * FS else None
        # Even the guarded timer cannot push us beyond the normal queue bound.
        if left > 4 * FS:
            return None
        if continuation and left > self.continuation_lead * FS:
            # A direct receiver cannot have played the previous media faster
            # than its duration. Do not bet on another timely progress report.
            return max(
                0.0,
                self.earliest_play
                - time.monotonic()
                - self.continuation_lead * FS / RATE,
            )
        return 0.0

    async def _accept_idle(self, parent, epoch):
        # A completed standby packet cannot win on a timer, a pause or a hint.
        # Wake on either a real cancellation or the irrevocable speech send.
        w = self.worker
        while self.sent == parent and w.buffer.epoch == epoch:
            if w.closed or w.error:
                return False
            w.generation_ready.clear()
            await w.generation_ready.wait()
        if self.sent == parent and not self.queue and w.buffer.epoch != epoch:
            self._log("standby_used")
            return True
        self._log("standby_discarded")
        return False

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
                after = max(
                    (i + 1 for i, p in enumerate(self.queue) if p.item.speech_samples),
                    default=0,
                )
                choices = self._edges()[after:]
                for edge in choices[:-1]:
                    minimum = self.published + round(
                        self._first_cost(edge, self.replace_reserve) * RATE
                    )
                    if edge.position and edge.position >= minimum:
                        return edge, True, 0
            if len(self.queue) < MAX_PENDING and lead <= 1.45:
                return end, True, 0
        elif not (b.receiving and b.position):
            if (
                self.max_listen
                and self.look == 7
                and self.allow_replacement
                and not b.position
                and b.receiving
                and self.sent.position
                and len(self.queue) < MAX_PENDING
                and not any(p.item.speech_samples for p in self.queue)
            ):
                # A 640 ms packet can start with quiet, then contain the first
                # words. Keep the seven real lookahead ticks intact. Only do
                # this if waiting for a whole packet would miss this slot.
                listen = (need - len(b.samples) + FS - 1) // FS
                if 0 < listen <= self.max_listen:
                    # Shorter first speech leaves less time for the *next*
                    # batch. Reserve the full active budget, including an
                    # extra 160 ms, before choosing this faster start.
                    for edge in self._edges():
                        low = self._first_cost(edge, self.active_reserve, listen)
                        remaining = (edge.position - self.published) / RATE
                        if remaining < low:
                            continue
                        if remaining < low + listen * FS / RATE:
                            if remaining <= low + 0.10:
                                return edge, True, listen
                            return None
                        break
            # Keep the GPU available while the provider is collecting audio.
            limit = self.compute_ema + (self.active_reserve if b.active else 0.54)
            if len(self.queue) <= MAX_PENDING - 2 and lead <= limit:
                return end, False, 0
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
            self.listening_cues,
            self.split_video is not None and self.split_video.pending is parent,
        )

    async def generate(self):
        w = self.worker
        try:
            while not w.closed and not w.error:
                w.generation_ready.clear()
                self.cancel()
                standby = self._can_prepare_idle()
                if standby:
                    self._log("standby_started")
                plan = (self.sent, False, 0) if standby else self._plan()
                if plan is None:
                    await w.generation_ready.wait()
                    continue
                parent, speak, listen = plan
                audio, offset, speech = preview(
                    w.buffer, parent, self.look, speak, listen
                )
                request = self._request(parent, audio, speech)
                w.generating_epoch = audio.epoch if speech else None
                begin = time.monotonic()
                w.arrivals.request(audio, begin, listen)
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
                    self._log("aborted", duration_ms=elapsed * 1000, standby=standby)
                    continue
                finally:
                    self.inflight = None
                    w.generating_epoch = None
                stop = time.monotonic()
                self.roundtrip_seconds += stop - begin
                if len(parts) != len(request.children):
                    raise RuntimeError("Incomplete branch")
                sample = stop - begin
                if self.service_sample is not None:
                    sample = self.service_sample(parts, sample)
                if parent.position >= 57 * FS:
                    self.compute_ema = 0.8 * self.compute_ema + 0.2 * min(0.8, sample)
                w.generated_frames += sum(len(part.frames) for part in parts)
                # A speculative idle pair is produced by a single timed evaluation.
                w.generation_seconds += parts[0].compute_seconds
                self.cancel()
                if standby and not await self._accept_idle(parent, audio.epoch):
                    continue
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
                        w.buffer.samples[:speech],
                        audio.pcm[listen * FS : listen * FS + speech],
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
                    item = Paired(batch, offset, speech, listen * FS)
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
            if (
                self.encoder_lead is not None
                and not item.speech_samples
                and a.sample_start - self.published > self.encoder_lead * FS
            ):
                # changed was cleared before taking this queue head. Neither
                # media clock nor irrevocable delivery depends on this encode.
                await self.changed.wait()
                continue
            encoded, pixels = await asyncio.to_thread(
                w.encode, item, previous, w.h264, w.mode
            )
            encoded_at = time.monotonic()
            # Encode before the deadline. The packet may still be replaced until
            # the actual send. GPU generation proceeds independently.
            while self.queue and self.queue[0] is packet and not self.stale(packet):
                wait = self._send_wait(item)
                if wait is not None and wait <= 1e-6:
                    break
                if self.optional_encoder is not None:
                    self.optional_encoder.offer(self, packet, previous)
                self.changed.clear()
                if wait is None:
                    await self.changed.wait()
                else:
                    try:
                        async with asyncio.timeout(wait):
                            await self.changed.wait()
                    except TimeoutError:
                        pass  # Recheck cancellation and parent identity before sending.
            if not self.queue or self.queue[0] is not packet or self.stale(packet):
                if self.encoder_lead is not None:
                    self._log(
                        "encoded_discard",
                        tick=a.sample_start // FS,
                        speech=int(bool(item.speech_samples)),
                    )
                continue
            if w.sent * FS != a.sample_start:
                raise RuntimeError("Noncontiguous publish")
            if self.optional_encoder is not None:
                revised = self.optional_encoder.choose(self, packet, encoded)
                if revised is not None:
                    item, encoded, pixels, encoded_at = revised
            self.queue.popleft()
            self._pop(packet)
            previous = pixels
            self.sent = packet.end
            self.sent_speech_epoch = a.epoch if item.speech_samples else None
            self._stop_obsolete()
            w.sent = packet.end.position // FS
            if item.speech_samples:
                w.unplayed.append(
                    (
                        (a.sample_start + item.speech_offset) // FS,
                        item.response_start,
                        item.speech_samples,
                    )
                )
                w.transcripts.published(
                    a.epoch, item.response_start + item.speech_samples
                )
                self._log(
                    "sent_speech",
                    prefix_ticks=item.speech_offset // FS,
                    response_start=item.response_start,
                    rendered=packet.ready,
                    encoded=encoded_at,
                    requested=packet.requested,
                    samples=item.speech_samples,
                )
            w.generation_ready.set()
            w.encoded_at = encoded_at
            if self.deadline_guard:
                self.earliest_play = (
                    max(self.earliest_play, time.monotonic()) + a.valid_samples / RATE
                )
            if self.split_video is None:
                await w.deliver(item, encoded, packet.requested)
            else:
                previous = await self.split_video.send(self, packet, encoded, pixels)
