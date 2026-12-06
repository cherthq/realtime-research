"""Bounded scalar timing evidence for continuous-render transitions."""

from collections import deque
import math
import time


class ContinuousTrace:
    EVENTS = frozenset(
        {
            "cancel_requested",
            "audio_wait_started",
            "audio_wait_finished",
            "generation_requested",
            "generation_completed",
            "batch_discarded",
            "batch_published",
            "hold_started",
            "hold_finished",
        }
    )
    FIELDS = frozenset(
        {
            "epoch",
            "audio_epoch",
            "audio_sample",
            "model_sample",
            "published_sample",
            "response_sample",
            "speech_samples",
            "buffered_samples",
            "needed_samples",
            "queued_batches",
            "frames",
            "remaining_frames",
            "frame_index",
            "duration_ms",
            "held_frames",
            "counted",
            "stale",
            "available",
        }
    )

    def __init__(self, *, clock=time.monotonic, capacity=256, enabled=True):
        self.enabled = enabled
        self.clock = clock
        self.started = clock()
        self.events = deque(maxlen=capacity)
        self.total = 0

    def add(self, event, **fields):
        if not self.enabled or event not in self.EVENTS:
            return
        row = {
            "event": event,
            "elapsed_ms": round((self.clock() - self.started) * 1000, 3),
        }
        for key, value in fields.items():
            if key not in self.FIELDS:
                continue
            if type(value) is bool or type(value) is int:
                row[key] = value
            elif type(value) is float and math.isfinite(value):
                row[key] = round(value, 3)
        self.events.append(row)
        self.total += 1

    def snapshot(self):
        return {
            "scope": "Runner monotonic clock; server scheduling, not receiver or phone playout. No media or text.",
            "dropped_events": self.total - len(self.events),
            "events": [dict(event) for event in self.events],
        }
