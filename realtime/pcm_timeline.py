"""Received PCM windows, independent of conversational turns and playback.

This candidate deliberately has no silence-triggered finish or idle producer.
A missing packet is not silence. Epochs are application media generations, not
provider response IDs. A caller must establish a safe boundary before rebinding
after cancellation; this module cannot infer one from a quiet gap.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from .contracts import AudioChunk, FRAME_SAMPLES, SAMPLE_RATE
from .streaming import LOOKAHEAD_SAMPLES, chunk_frames


@dataclass(frozen=True)
class PCMWindow:
    audio: AudioChunk
    source_start: int
    terminal_padding: int
    voiced_frames: tuple[bool, ...]

    @property
    def source_end(self):
        return self.source_start + self.audio.valid_samples


class ReceivedPCMTimeline:
    """Bounded ordered PCM queue; taking a window never changes received audio."""

    def __init__(self, *, capacity_seconds=8.0, model_position=0):
        if not math.isfinite(capacity_seconds) or capacity_seconds < 1.56:
            raise ValueError("Capacity must cover a full native window and lookahead")
        if (
            type(model_position) is not int
            or model_position < 0
            or model_position % FRAME_SAMPLES
        ):
            raise ValueError(
                "Model position must be a nonnegative native-frame boundary"
            )
        self.capacity = round(capacity_seconds * SAMPLE_RATE)
        self.model_position = model_position
        self.epoch = -1
        self.source_position = 0
        self.received_position = 0
        self.pending_samples = 0
        self.blocks = deque()
        self.ended = False
        self.bound = False
        self.cancelled_samples = 0

    def bind(self, epoch: int, source_start: int):
        """Bind only at an externally established media boundary, never a timer."""
        if type(epoch) is not int or epoch <= self.epoch:
            raise ValueError("Media generation must increase")
        if type(source_start) is not int or source_start < self.received_position:
            raise ValueError("Source position cannot move backwards")
        if self.bound and not (self.ended and self.pending_samples == 0):
            raise ValueError("Cancel or drain the previous stream before binding")
        self.epoch = epoch
        self.source_position = self.received_position = source_start
        self.ended, self.bound = False, True

    def append(self, epoch: int, source_start: int, pcm: np.ndarray) -> bool:
        if not self.bound or epoch != self.epoch:
            return False
        if self.ended:
            raise ValueError("Cannot append after explicit end")
        if type(source_start) is not int or source_start != self.received_position:
            raise ValueError("Missing, duplicate or reordered source samples")
        if pcm.dtype != np.int16 or pcm.ndim != 1:
            raise ValueError("Expected mono PCM16")
        if self.pending_samples + len(pcm) > self.capacity:
            raise BufferError("Received PCM queue exceeded its explicit bound")
        if len(pcm):
            self.blocks.append(pcm.copy())
            self.pending_samples += len(pcm)
            self.received_position += len(pcm)
        return True

    def end(self, epoch: int) -> bool:
        """Only a real stream terminal event permits final-window padding."""
        if not self.bound or epoch != self.epoch:
            return False
        self.ended = True
        return True

    def cancel(self) -> int:
        discarded = self.pending_samples
        self.cancelled_samples += discarded
        self.blocks.clear()
        self.pending_samples = 0
        self.source_position = self.received_position
        self.bound = False
        return discarded

    @property
    def required_samples(self):
        return chunk_frames(self.model_position) * FRAME_SAMPLES + LOOKAHEAD_SAMPLES

    def _peek(self, count):
        result = np.empty(count, dtype=np.int16)
        offset = 0
        for block in self.blocks:
            take = min(len(block), count - offset)
            result[offset : offset + take] = block[:take]
            offset += take
            if offset == count:
                break
        return result

    def _consume(self, count):
        remaining = count
        while remaining:
            block = self.blocks.popleft()
            used = min(remaining, len(block))
            remaining -= used
            if used < len(block):
                self.blocks.appendleft(block[used:])
        self.pending_samples -= count
        self.source_position += count

    def take(self) -> PCMWindow | None:
        if not self.bound or not self.pending_samples:
            return None
        count = chunk_frames(self.model_position) * FRAME_SAMPLES
        if not self.ended and self.pending_samples < count + LOOKAHEAD_SAMPLES:
            return None
        available = min(count, self.pending_samples)
        arrived = self._peek(min(count + LOOKAHEAD_SAMPLES, self.pending_samples))
        pcm = np.zeros(count, dtype=np.int16)
        pcm[:available] = arrived[:available]
        lookahead = np.zeros(LOOKAHEAD_SAMPLES, dtype=np.int16)
        future = arrived[count:]
        lookahead[: len(future)] = future
        audio = AudioChunk(
            "continuous-provider-pcm",
            self.epoch,
            self.model_position,
            pcm,
            available,
            lookahead,
        )
        activity = tuple(
            bool(np.mean(frame.astype(np.float32) ** 2) > 48**2)
            for frame in pcm.reshape(-1, FRAME_SAMPLES)
        )
        result = PCMWindow(audio, self.source_position, count - available, activity)
        self._consume(available)
        self.model_position += count
        return result


class SamplePresentationClock:
    """One fixed media origin; misses are reported, never hidden by retiming."""

    def __init__(self, origin: float):
        if not math.isfinite(origin):
            raise ValueError("Invalid presentation origin")
        self.origin = origin
        self.next_sample = None
        self.late_windows = 0
        self.maximum_lateness = 0.0

    def accept(self, window: PCMWindow, ready_at: float):
        if not math.isfinite(ready_at):
            raise ValueError("Invalid readiness timestamp")
        if self.next_sample is not None and window.source_start != self.next_sample:
            raise ValueError(
                "Presentation requires an explicit rebind after a discontinuity"
            )
        due = self.origin + window.source_start / SAMPLE_RATE
        late = max(0.0, ready_at - due)
        if late > 1e-6:
            self.late_windows += 1
            self.maximum_lateness = max(self.maximum_lateness, late)
        self.next_sample = window.source_end
        return due, late
