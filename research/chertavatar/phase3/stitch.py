"""Try a same-response VAE join without extending the playout deadline.

One completed packet is always ready before this optional lane can start.
It never consumes the main H.264 history. No proposal crosses a call,
response or epoch boundary and the renderer never reads a proposal back.
"""

import asyncio
import json
import time
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Offer:
    parent: object
    tail: np.ndarray
    next_head: np.ndarray


def accepts(first, second, epoch):
    a, b = first.item, second.item
    x, y = a.batch.audio, b.batch.audio
    proposal = getattr(b.batch, "overlap", None)
    return (
        proposal is not None
        and proposal.parent is first.end
        and a.speech_samples > 0
        and b.speech_samples > 0
        and x.epoch == y.epoch == epoch
        and x.response_id == y.response_id != "idle"
        and a.speech_offset + a.speech_samples == x.valid_samples
        and b.speech_offset == 0
        and a.response_start + a.speech_samples == b.response_start
        and x.sample_start + x.valid_samples == y.sample_start == first.end.position
        and len(a.batch.frames) == len(b.batch.frames) == 16
    )


def revised(item, fragment, *, tail):
    rgb = item.batch.frames
    if not (
        rgb.dtype == fragment.dtype == np.uint8
        and rgb.shape[1:] == fragment.shape[1:]
        and len(fragment) == (8 if tail else 6)
    ):
        raise ValueError("Invalid correction interval")
    frames = rgb.copy()
    frames[slice(-8, None) if tail else slice(None, 6)] = fragment
    return replace(item, batch=replace(item.batch, frames=frames))


def speech(data):
    """Validate that the alternative encode preserved the actual audio bytes."""
    n = int.from_bytes(data[:4], "big")
    h = json.loads(data[4 : 4 + n])
    left, right = 4 + n, 4 + n + h["audioSize"]
    if not left < right < len(data):
        raise ValueError("Missing speech or picture in a join")
    timing = ("start", "epoch", "response", "speechSamples", "speechOffset")
    return tuple(h[k] for k in timing), data[left:right]


def encode(encoder, previous, mode, item, replacement):
    try:
        # Start a separate keyframe. Sharing an encoder with a discarded
        # version could put a future P-frame on the wrong reference.
        child = revised(item, replacement, tail=True)
        audio_state, _ = previous
        t = time.monotonic()
        data, pixels = encoder(child, (audio_state, None), True, mode)
        return child, data, pixels, time.monotonic(), t
    except (ValueError, TypeError, RuntimeError, OSError) as exc:
        return exc


class Opportunistic:
    """One speculative encoder task per call. The sender never awaits it."""

    def __init__(self):
        self.pending = None

    def offer(self, runner, first, previous):
        queue, worker = runner.queue, runner.worker
        if len(queue) < 2 or previous is None or not worker.h264:
            return
        second = queue[1]
        if not accepts(first, second, worker.buffer.epoch):
            return
        if self.pending is not None:
            p, q, future = self.pending
            if (first is p and second is q) or not future.done():
                return
        proposal = second.item.batch.overlap
        future = asyncio.get_running_loop().run_in_executor(
            None,
            encode,
            worker.encode,
            previous,
            worker.mode,
            first.item,
            proposal.tail,
        )
        self.pending = first, second, future
        runner._log("join_offered")

    def choose(self, runner, first, encoded):
        if self.pending is None or self.pending[0] is not first:
            return None
        _, second, future = self.pending
        if not future.done():
            runner._log("join_expired")
            return None
        self.pending = None
        if (
            len(runner.queue) < 2
            or runner.queue[0] is not first
            or runner.queue[1] is not second
            or not accepts(first, second, runner.worker.buffer.epoch)
        ):
            runner._log("join_stale")
            return None
        result = future.result()
        if isinstance(result, Exception):
            runner._log("join_failed", kind=type(result).__name__)
            return None
        child, data, pixels, completed, start = result
        if speech(data) != speech(encoded):
            raise ValueError("Re-encoding changed synchronized PCM or timing")
        # No await between this transaction and the actual send frontier.
        # Replace the pending head, leaving the edge token and snapshot alone.
        offer = second.item.batch.overlap
        head = revised(second.item, offer.next_head, tail=False)
        runner.queue[1] = replace(second, item=head)
        runner._log(
            "join_selected",
            next_end=second.end.position,
            encode_ms=1000 * (completed - start),
            spare_ms=1000 * (time.monotonic() - completed),
            bytes_delta=len(data) - len(encoded),
        )
        return child, data, pixels, completed
