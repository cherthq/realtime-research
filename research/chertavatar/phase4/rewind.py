"""Verify whether a speculative idle encode advances a published H.264 chain."""

import hashlib
import io
import time

import numpy as np
from prompt import PromptCall
from research.chertavatar.phase2.stream import FS
from video_codec import encode

from phase3.cadence import packet

from .separate import pictures


def check(packets, attempts, stream):
    """Re-encode the *same* delivered RGB twice after the timed run, in order."""
    start = 0
    span = 0
    original = bytearray()
    actual = bytearray()
    history = planned = None
    degraded = set()
    for tick, img in packets:
        if tick != start or tick not in attempts:
            raise ValueError("Unmatched delivered image")
        start += len(img)
        if not tick:
            clean = observed = encode(img, True)
        else:
            # Reconstruct only the encoder state after an abandoned attempt.
            # None of the discarded RGB is a reference for a sent P-frame.
            if attempts[tick] > 1 and history is not None:
                degraded.add(tick)
                history.encoder = None
            observed, history = packet(img, tick, history, span=4)
            clean, planned = packet(img, tick, planned, span=4)
        for target, part in ((actual, observed), (original, clean)):
            bits, tail = pictures(part, len(img))
            if tail:
                raise ValueError("Unexpected codec suffix")
            for pic in bits:
                target.extend(pic)
        span += 1

    if stream != actual:
        raise ValueError("Actual encoder output does not match predicted retries")
    if not degraded and original != actual:
        raise ValueError("Unexpected picture change on an unconsumed encoder")

    def changes(buf):
        import av

        with av.open(io.BytesIO(buf), format="h264") as s:
            s.streams.video[0].codec_context.thread_count = 1
            y = np.stack([f.to_ndarray(format="gray") for f in s.decode(video=0)])
        if len(y) != start:
            raise ValueError("Incomplete playback")
        visible = np.flatnonzero(np.arange(start) % 25 != 24)
        delta = np.abs(np.diff(y[visible].astype(np.int16), axis=0)).mean(axis=(1, 2))
        indices = np.searchsorted(visible, sorted(degraded)) - 1
        return delta[indices] / np.diff(visible)[indices]

    return {
        "packets": span,
        "pixels": [
            hashlib.sha256(memoryview(np.ascontiguousarray(img)).cast("B")).hexdigest()
            for _, img in packets
        ],
        "reference": hashlib.sha256(original).hexdigest(),
        "actual": hashlib.sha256(actual).hexdigest(),
        "plain": len(original),
        "observed": len(actual),
        "lost": sorted(degraded),
        "plain_steps": changes(original).tolist() if degraded else [],
        "observed_steps": changes(actual).tolist() if degraded else [],
    }


class Audit:
    """Keep only references to issued, immutable CPU pictures until the audit."""

    def __init__(self, w):
        if not isinstance(w, PromptCall):
            raise TypeError("Use the local offline sink")
        self.encode = w.encode
        self.items = []
        self.costs = []
        self.counts = {}

    def track(self, item, *args):
        start = time.monotonic()
        result = self.encode(item, *args)
        tick = item.batch.audio.sample_start // FS
        self.counts[tick] = self.counts.get(tick, 0) + 1
        self.costs.append((tick, (time.monotonic() - start) * 1000))
        return result

    def observe(self, w):
        try:
            row = check(self.items, self.counts, w.video)
            row.update(costs=self.costs.copy(), attempts=sum(self.counts.values()))
            return row
        finally:
            self.items.clear()


def watch(runner, lead):
    worker = runner.worker
    audit = Audit(worker)
    deliver = worker.deliver

    async def record(item, data, requested):
        await deliver(item, data, requested)
        audit.items.append((item.batch.audio.sample_start // FS, item.batch.frames))

    worker.encode = audit.track
    worker.deliver = record
    worker.score_wire = audit.observe
    runner.encoder_lead = lead
