"""Preserve full model history while shortening one strictly digital idle.

An opt-in, single-utterance timing experiment. The render owner counts
25 Hz model ticks. The sender removes at most two interior quiet ticks
before encoding. The two endpoints survive. The next model packet has
its original random state, lookahead, and speech samples. The VM reports
progress in physical time, mapped to the original committed positions.
"""

import hashlib
import time
from dataclasses import replace
from functools import partial
from itertools import product

import numpy as np

from phase3.deadline import ReceiptGate

MODES = ("joint7", "even7", "calm7")
TICKS = 16
DROP = 2
FS = 1920
MIN_SECONDS = 1.54
RESERVE = 0.08


def choose(frames, mode):
    if frames.shape != (TICKS, 384, 512, 3) or frames.dtype != np.uint8:
        raise ValueError("Need the full idle window")
    if mode == "even7":
        return (4, 11)
    if mode != "calm7":
        raise ValueError("Unknown presentation rule")

    # Independent motion minima can be adjacent to a blink. Charge the
    # larger of the change across the skipped picture and either neighbor.
    def cost(pixels):
        d = np.abs(np.diff(pixels, axis=0)).mean((1, 2, 3))
        span = np.abs(pixels[2:] - pixels[:-2]).mean((1, 2, 3))
        return np.maximum(span, np.maximum(d[:-1], d[1:]))

    grid = frames[:, ::8, ::8].astype(np.int16)
    c = cost(grid) + cost(grid[:, 5:34, 18:46])
    return min(
        product(range(3, 7), range(9, 13)),
        key=lambda ij: (
            max(c[i - 1] for i in ij),
            sum(c[i - 1] for i in ij),
            abs(ij[0] - 4) + abs(ij[1] - 11),
        ),
    )


def visible(indices):
    if (
        len(indices) != 2
        or indices[0] not in range(3, 7)
        or indices[1] not in range(9, 13)
    ):
        raise ValueError("Only two separated interior ticks can be omitted")
    return tuple(i for i in range(16) if i not in indices)


def available(item, elapsed, through, tick, waiting):
    a = item.batch.audio
    return not (
        not waiting
        or not np.isfinite(elapsed + through)
        or elapsed < 0
        or through <= 0
        or elapsed + through - DROP / 25 < MIN_SECONDS + RESERVE
        or a.response_id != "idle"
        or item.speech_samples
        or item.speech_offset
        or a.sample_start != tick * FS
        or tick < 57
        or (tick - 25) % 16
        or a.valid_samples != len(a.pcm)
        or len(a.pcm) != TICKS * FS
        or len(a.lookahead) != 7 * FS
        or np.any(a.pcm)
        or np.any(a.lookahead)
    )


def reduce_idle(item, omit):
    indices = list(visible(omit))
    a = item.batch.audio
    if not available(item, 1.0, 1.0, a.sample_start // FS, True):
        raise ValueError("Do not retime any actual sound")
    samples = len(indices) * FS
    short = replace(a, pcm=a.pcm[:samples], valid_samples=samples)
    b = replace(item.batch, frames=item.batch.frames[indices], audio=short)
    return replace(item, batch=b)


class Sender:
    def __init__(self, label, call):
        if label not in MODES:
            raise ValueError("Unknown comparison")
        self.label = label
        self.call = call
        self.candidates = {}
        self.original = []
        self.receipt = ReceiptGate()
        self.issued = None
        self.names = []
        self.attempts = 0
        self.end = 0

    def map_tick(self, tick):
        if self.issued is None:
            return tick
        start = self.issued["model"]
        if start <= tick <= start + TICKS - DROP:
            i = tick - start
            return start + (
                TICKS if i == TICKS - DROP else visible(self.issued["omit"])[i]
            )
        return tick

    def propose(self, item, *, started, stalled):
        w = self.call
        b = w.buffer
        tick = item.batch.audio.sample_start // FS
        now = time.monotonic()
        first = w.arrivals.times.get(1)
        # There is one serialized encode worker per call. A retry does
        # not spend the allowance unless delivery commits that exact item.
        self.candidates.clear()
        if (
            self.label != "joint7"
            and self.issued is None
            and first is not None
            and w.arrivals.epoch == b.epoch
            and not started
            and self.receipt.stable(now)
            and not stalled
        ):
            elapsed = now - first
            through = (tick + TICKS - self.receipt.tick) / 25 - (now - self.receipt.at)
            if available(
                item, elapsed, through, tick, bool(len(b.samples) or b.position)
            ):
                drop = choose(item.batch.frames, self.label)
                self.candidates[tick] = {
                    "model": tick,
                    "omit": drop,
                    "elapsed": elapsed,
                    "through": through,
                }
                self.attempts += 1
                return drop
        return None

    def accept(self, start):
        edit = self.candidates.pop(start, None)
        if edit is not None:
            if self.issued is not None:
                raise ValueError("Multiple contractions in a turn")
            self.issued = edit
        return edit

    def progress(self, tick, underrun):
        point = self.map_tick(tick)
        self.receipt.observe(point, time.monotonic(), underrun)
        return point

    def encode(self, item, previous, h264, mode):
        from video_codec import encode_live

        from phase3.cadence import packet

        w = self.call
        tick = item.batch.audio.sample_start // FS
        drop = self.propose(item, started=w.first_reply is not None, stalled=w.gaps)
        if drop:
            item = reduce_idle(item, drop)
        seq = partial(packet, span=4, quiet_trim=DROP if tick in self.candidates else 0)
        return encode_live(item, previous, h264, mode, sequence=seq)

    def install(self):
        from .heap_policy import stationary

        w = self.call
        progress = w.progress
        deliver = w.deliver
        measure = w.measure

        def update(tick, underrun=False):
            progress(self.progress(tick, underrun), underrun)

        async def commit(item, packet, requested):
            start = item.batch.audio.sample_start // FS
            edit = self.accept(start)
            self.original.append(item.batch.frames)
            await deliver(item, packet, requested)
            row = w.trace[-1]
            if row[0] != start or row[1] != len(item.batch.frames) - (
                DROP if edit else 0
            ):
                raise ValueError("Delivery disagrees with the encoded plan")
            self.names.append(start)
            # Keep the actual receiver sample and picture indices here.
            # Feedback still uses the untouched model start in w.blocks.
            row[0] = self.end
            self.end += row[1]

        async def run(*args):
            with stationary(True) as snapshot:
                result = await measure(*args)
            result["heap"] = snapshot
            return result

        w.measure = run
        w.progress = update
        w.deliver = commit
        w.encode = self.encode
        w.score_wire = self.audit

    def audit(self, w):
        import io

        import av

        with av.open(io.BytesIO(w.video), format="h264") as source:
            source.streams.video[0].codec_context.thread_count = 1
            decoded = np.stack(
                [f.to_ndarray(format="gray") for f in source.decode(video=0)]
            )
        if len(decoded) != self.end or len(self.names) != len(w.trace):
            raise ValueError("Receiver omitted a packet")
        ticks = []
        hashes = []
        t = 0
        for packet, original, start in zip(
            w.trace, self.original, self.names, strict=True
        ):
            if start != t:
                raise ValueError("Missing model history")
            t += len(original)
            hashes.append(hashlib.sha256(original.tobytes()).hexdigest())
            ids = tuple(range(len(original)))
            if self.issued and start == self.issued["model"]:
                ids = visible(self.issued["omit"])
            if len(ids) != packet[1]:
                raise ValueError("The receipt and encoded count disagree")
            ticks.extend(start + i for i in ids)
        self.original.clear()
        # All native frames are decoded for dependency checks. As in the
        # other screens the displayed motion excludes one tick in 25.
        pick = np.arange(len(decoded))
        pick = pick[pick % 25 != 24]
        d = decoded[pick].astype(np.int16)
        changes = np.abs(np.diff(d, axis=0)).mean(axis=(1, 2))
        face = np.abs(np.diff(d[:, 48:252, 148:364], axis=0)).mean(axis=(1, 2))
        return {
            "edit": self.issued,
            "attempts": self.attempts,
            "hashes": hashes,
            "model": self.names,
            "kept": ticks,
            "shown": [ticks[i] for i in pick[1:]],
            "change": changes.tolist(),
            "face": face.tolist(),
        }


def install(label, runner):
    if runner.deadline_guard or runner.split_video is not None:
        raise ValueError("Only the ordinary direct research sink is supported")
    Sender(label, runner.worker).install()


if __name__ == "__main__":
    from pathlib import Path

    from phase3.pace import MODES as standard
    from phase3.pace import main

    main(
        modes=dict.fromkeys(MODES, standard["joint7"]),
        tune=install,
        extra_sources=(Path(__file__), Path(__file__).with_name("heap_policy.py")),
    )
