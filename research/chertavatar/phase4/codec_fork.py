"""After a timed playback, keep each RGB picture fixed and change only coding."""

import hashlib
import io
import time

import numpy as np
from research.chertavatar.phase2.stream import FS
from video_codec import encode

from . import continuity
from .rewind import Audit
from .separate import pictures
from .video_check import keyframe


def encode_all(packets, attempts, sequence):
    state = None
    frames = []
    sequence_start = 0
    for tick, x in packets:
        if tick != sequence_start or tick not in attempts:
            raise ValueError("Noncontiguous reference")
        sequence_start += len(x)
        if tick == 0:
            payload = encode(x, True)
        else:
            if attempts[tick] > 1 and state is not None:
                # A speculative encoding already consumed this linear owner.
                state.encoder = None
            payload, state = sequence(x, tick, state)
        parts, extra = pictures(payload, len(x))
        if extra:
            raise ValueError("Extra encoded frame")
        frames.extend(parts)
    return frames


def luma(clip, at):
    import av

    with av.open(io.BytesIO(b"".join(clip)), format="h264") as stream:
        stream.streams.video[0].codec_context.thread_count = 1
        n = 0
        samples = []
        for n, pic in enumerate(stream.decode(video=0), 1):
            if at - 8 <= n - 1 < at + 8:
                samples.append(pic.to_ndarray(format="gray"))
    if n != len(clip) or len(samples) != 16:
        raise ValueError("Wrong decoded duration")
    return np.stack(samples)


def shift(values, at, who):
    ids = np.arange(at - 8, at + 8)
    display = ids % 25 != 24
    delta = np.diff(values[display].astype(np.float32), axis=0)
    span = np.diff(ids[display])
    step = np.mean(np.abs(delta), axis=(1, 2)) / span
    i = np.searchsorted(ids[display], at) - 1
    return {
        who + "_join": float(step[i]),
        who + "_worst": float(step.max()),
        who + "_mean": float(step.mean()),
        who + "_flash": float(abs(delta[i].mean()) / span[i]),
    }


def evaluate(items, at, counts, earlier, wire, continuous):
    old = encode_all(items, counts, earlier)
    alt = encode_all(items, counts, continuity.packet)
    if b"".join(alt if continuous else old) != wire:
        raise ValueError("Could not reproduce the actual emitted video")
    pictures = []
    for tick, img in items:
        pictures.extend(x for i, x in enumerate(img, tick) if at - 8 <= i < at + 8)
    raw = np.stack(pictures)
    y = raw.astype(np.float32) @ np.asarray([0.299, 0.587, 0.114], np.float32)
    if len(old) != len(alt) or len(y) != 16:
        raise ValueError("Mismatched sample")
    return {
        "tick": at,
        "tracked": continuous,
        "split": any(len(x) == 8 for t, x in items if t < at),
        "packets": len(items),
        "rgb": hashlib.sha256(raw.tobytes()).hexdigest(),
        "attempts": sum(counts.values()),
        "independent": keyframe(old[at]),
        "continued": keyframe(alt[at]),
        "old_bytes": sum(map(len, old)),
        "new_bytes": sum(map(len, alt)),
        "actual": len(wire),
        **shift(y, at, "rgb"),
        **shift(luma(old, at), at, "original"),
        **shift(luma(alt, at), at, "carry"),
    }


class Probe(Audit):
    def __init__(self, worker, original, continuous):
        super().__init__(worker)
        self.start = None
        self.recovery = None
        self.original = original
        self.continuous = continuous

    def observe(self, w):
        try:
            report = evaluate(
                self.items,
                self.start,
                self.counts,
                self.original,
                w.video,
                self.continuous,
            )
            if self.recovery is not None:
                report["recovery"] = self.recovery
            return report
        finally:
            self.items.clear()


def watch(worker, original, continuous, *, recovery=False):
    audit = Probe(worker, original, continuous)
    deliver = worker.deliver

    async def record(item, data, requested):
        entered = time.monotonic()
        await deliver(item, data, requested)
        tick = item.batch.audio.sample_start // FS
        if (
            recovery
            and worker.playback_cut is not None
            and not item.speech_samples
            and audit.recovery is None
            and entered >= worker.playback_cut
        ):
            # Only keep the interval from the cancel confirmation to the
            # first idle receipt. A prepared branch may precede the cut.
            cut = worker.playback_cut
            where, ms = audit.costs[-1]
            if where != tick:
                raise RuntimeError("Wrong recovery packet")
            audit.recovery = {
                "tick": tick,
                "requested": (requested - cut) * 1000,
                "compute": item.batch.compute_seconds * 1000,
                "codec": ms,
                "encoded": (worker.encoded_at - cut) * 1000,
                "entered": (entered - cut) * 1000,
                "received": (time.monotonic() - cut) * 1000,
            }
        audit.items.append((tick, item.batch.frames))
        if item.speech_samples and audit.start is None:
            audit.start = tick

    worker.encode = audit.track
    worker.deliver = record
    worker.score_wire = audit.observe
