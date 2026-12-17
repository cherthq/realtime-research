"""Paced VM test of a two-part video payload on a committed speech packet.

PCM and the first eight frames are sent immediately. The remaining video
has a pre-encoded fallback and its own release deadline. The VM receiver
credits only delivered pictures and verifies that every second part arrived
before its scheduled presentation. This is not a FaceTime packet format.
"""

import asyncio
import hashlib
import json
import time
from dataclasses import replace

import numpy as np
from prompt import FRAME, RATE
from protocol import signals
from realtime.contracts import HEIGHT, WIDTH
from research.chertavatar.phase2.stream import FS
from video_codec import encode

from phase3.stitch import accepts, revised


def pictures(data, count):
    pos = 0
    frames = []
    for _ in range(count):
        size = int.from_bytes(data[pos : pos + 4], "big")
        pos += 4
        if not size or pos + size > len(data):
            raise ValueError("Incomplete video packet")
        frames.append(data[pos : pos + size])
        pos += size
    return frames, data[pos:]


def separate(data):
    pos = 4 + int.from_bytes(data[:4], "big")
    header = json.loads(data[4:pos])
    stop = pos + header["audioSize"]
    if not (
        header["audioSize"] == 16 * FRAME * 2
        and len(header["motion"]) == len(header["speech"]) == 16
        and header["speechSamples"] == 16 * FS
        and header["speechOffset"] == 0
    ):
        raise ValueError("Only complete speech can use split publication")
    original = data[stop:]
    _, rest = pictures(original, 8)
    tail, extra = pictures(rest, 8)
    if extra:
        raise ValueError("Unexpected video after the tail")
    info = {**header, "motion": header["motion"][:8], "speech": header["speech"][:8]}
    meta = json.dumps(info, allow_nan=False).encode()
    part = len(meta).to_bytes(4, "big") + meta + data[pos : -len(rest)]
    return part, header, tail


def update(a, proposal):
    start = time.monotonic()
    data = encode(proposal.tail, True)
    frames, rest = pictures(data, 8)
    if rest:
        raise ValueError("Unexpected extra tail")
    x = a.batch.frames[7, ::4, ::4].astype(np.int16)
    meta, last = signals(proposal.tail, a.batch.audio.pcm[8 * FS :], x)
    return frames, meta, last, time.monotonic() - start


def eligible(first, played):
    item = first.item
    return (
        (first.end.position // FS - 25) % 32 == 0
        and item.speech_samples == 16 * FS
        and not item.speech_offset
        and item.batch.audio.sample_start - played == 4 * FS
    )


class Release:
    pending = None

    async def choose(self, r, first, deadline):
        """Never wait for missing media. Only spend time with a ready fallback."""
        epoch = first.item.batch.audio.epoch
        while r.worker.buffer.epoch == epoch and r.sent is first.end:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            try:
                async with asyncio.timeout(left):
                    if not r.queue:
                        r.changed.clear()
                        await r.changed.wait()
                        continue
                    second = r.queue[0]
                    if not accepts(first, second, epoch):
                        break
                    candidate = await asyncio.to_thread(
                        update, first.item, second.item.batch.overlap
                    )
                    if (
                        time.monotonic() <= deadline
                        and r.queue
                        and r.queue[0] is second
                        and accepts(first, second, r.worker.buffer.epoch)
                        and r.sent is first.end
                    ):
                        return second, candidate
                    break
            except TimeoutError:
                break
            except (TypeError, RuntimeError, OSError, ValueError) as exc:
                r._log("video_tail_error", kind=type(exc).__name__)
                break
        return None

    async def send(self, r, first, data, pixels):
        w = r.worker
        a = first.item
        if not eligible(first, r.published):
            await w.deliver(a, data, first.requested)
            return pixels

        # This run only supports the instrumented local sink. It has exactly
        # one writer. It must never patch media after the tail is delivered.
        if not hasattr(w, "picture_hashes") or r.optional_encoder is not None:
            raise ValueError("Use the paced receiver with one video encoder")
        head, metadata, tail = separate(data)
        if not any(metadata["speech"][8:]):
            await w.deliver(a, data, first.requested)
            return pixels
        self.pending = first.end
        start = time.monotonic()
        base = len(w.video)
        try:
            await w.deliver(a, head, first.requested)
            choice = await self.choose(r, first, start + 0.310)
        finally:
            self.pending = None
        block = w.blocks[-1]
        at = block["at"] + 8 * FRAME
        if block["start"] != metadata["start"] or at != w.end:
            raise ValueError("Out of order picture delivery")

        extra = 0
        cost = 0.0
        changes = metadata["motion"][8:]
        if choice is not None:
            # No await between rechecking the epoch and writing the new tail
            # plus its matched head. Restart prediction on both sides.
            second, (updated, info, last, cost) = choice
            if info["speech"] != metadata["speech"][8:]:
                raise ValueError("Speech mask changed")
            child = revised(
                second.item, second.item.batch.overlap.next_head, tail=False
            )
            r.queue[0] = replace(second, item=child)
            extra = sum(map(len, updated)) - sum(map(len, tail))
            tail, changes = updated, info["motion"]
            pixels = ((last, pixels[0][1]), None)

        for frame in tail:
            w.video.extend(frame)
        arrival = time.monotonic()
        margin = w.origin + at / RATE - arrival
        block["motion"].extend(changes)
        block["speech"].extend(metadata["speech"][8:])
        w.end += 8 * FRAME
        w.trace[-1][1] = 16
        w.picture_sizes[-1] = len(w.video) - base
        w.picture_hashes[-1] = hashlib.sha256(memoryview(w.video)[base:]).hexdigest()
        r._log(
            "video_tail",
            boundary=first.end.position // FS,
            selected=int(choice is not None),
            available_ms=1000 * margin,
            elapsed_ms=1000 * (arrival - start),
            encode_ms=1000 * cost,
            bytes_delta=extra,
            cancelled=int(w.buffer.epoch != a.batch.audio.epoch),
        )
        if margin <= 0:
            raise ValueError("Audio ran out of matching video")
        return pixels


def transitions(video, ticks, boundaries):
    """Measure luma change per source tick on both sides of every potential edit."""
    if not boundaries:
        return []
    retained = ticks[ticks % 25 != 24]
    data = video[retained].astype(np.int16)
    delta = np.diff(data, axis=0)
    stride = np.diff(retained)
    avg = np.abs(delta).mean(axis=(1, 2)) / stride
    face = (
        np.abs(
            delta[:, HEIGHT // 6 : HEIGHT * 35 // 48, WIDTH // 4 : 3 * WIDTH // 4]
        ).mean(axis=(1, 2))
        / stride
    )
    luma = np.abs(delta.mean(axis=(1, 2))) / stride

    def measure(t):
        # An edge over a dropped preview tick spans two source ticks.
        lo, cut, mid, head, end = (
            np.searchsorted(retained, [t - 9, t - 8, t, t + 6, t + 9]) - 1
        )
        if lo < 0 or end >= len(avg):
            raise ValueError("Missing neighbourhood around a speech edge")
        region = slice(lo, end + 1)
        return {
            "tick": int(t),
            "step": float(avg[mid]),
            "peak": float(avg[region].max()),
            "face": float(face[mid]),
            "face_peak": float(face[region].max()),
            "split": float(avg[cut]),
            "exit": float(avg[head]),
            "flash": float(luma[region].max()),
            "motion": float(avg[region].mean()),
        }

    return [measure(t) for t in boundaries]


def score_wire(w):
    """Check the *decoded* ordered bitstream once the timed replay has ended."""
    import io
    from itertools import pairwise

    import av

    with av.open(io.BytesIO(w.video), format="h264") as source:
        source.streams.video[0].codec_context.thread_count = 1
        frames = np.stack([f.to_ndarray(format="gray") for f in source.decode(video=0)])
    n = 0
    for tick, count, *_ in w.trace:
        if tick != n:
            raise ValueError("Non-contiguous input to the decoder")
        n += count
    if n != len(frames) or frames.shape[1:] != (HEIGHT, WIDTH):
        raise ValueError("Incomplete picture timeline")
    boundaries = [
        b[0]
        for a, b in pairwise(w.trace)
        if a[1] == b[1] == 16
        and a[2] == 16 * FS
        and b[2] > 0
        and (b[0] - 25) % 32 == 0
        and a[6] == b[6]
    ]
    return transitions(frames, np.arange(n), boundaries)
