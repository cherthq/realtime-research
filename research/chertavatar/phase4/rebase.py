"""Start a full speech interval at an *interior* idle checkpoint.

Split only an untouched all-idle packet. Its second half is the fallback
right up to the irreversible send. First speech still consumes exactly
16 ticks and every future packet remains on that new grid. Only the first
turn of an all-quiet warmed session qualifies. This is a research policy.
"""

import time
from dataclasses import dataclass, replace

import numpy as np
from research.chertavatar.phase2.stream import (
    FIRST,
    FS,
    MAX_PENDING,
    RATE,
    STEP,
    Edge,
    ready,
)

from phase3.deadline import ReceiptGate

HALF = STEP // 2
HOP = HALF * FS
LIMITS = {
    # Minimum time to a replacement, minimum from source packet one.
    "shiftA": (0.59, 1.48),
    "shiftB": (0.65, 1.56),
    "shiftC": (0.72, 1.64),
    "shiftD": (0.70, 1.5),
    "shiftE": (0.76, 1.5),
    "shiftF": (0.70, 1.56),
}


@dataclass(frozen=True)
class Cursor(Edge):
    # A new origin does not change the presentation tick.
    origin: int
    fallback: Edge | None = None

    @property
    def front(self):
        return (self.position - self.origin) % (32 * FS) == 0


def divide(packet, token):
    item = packet.item
    batch = item.batch
    audio = batch.audio
    if not (
        audio.response_id == "idle"
        and not item.speech_samples
        and not item.speech_offset
        and audio.valid_samples == len(audio.pcm) == 2 * HOP
        and audio.sample_start >= (FIRST + 32) * FS
        and (audio.sample_start - FIRST * FS) % (2 * HOP) == 0
        and packet.end.position == audio.sample_start + 2 * HOP
        and not isinstance(packet.end, Cursor)
        and len(batch.frames) == 2 * HALF
        and len(audio.lookahead) == 7 * FS
        and not np.any(audio.pcm)
        and not np.any(audio.lookahead)
    ):
        raise ValueError("Only an unshifted silent picture interval can be divided")
    cut = audio.sample_start + HOP
    head = Cursor(token, cut, cut, packet.end)

    def piece(start, child):
        a = replace(
            audio,
            sample_start=audio.sample_start + start * FS,
            valid_samples=HOP,
            pcm=audio.pcm[start * FS : start * FS + HOP].copy(),
        )
        b = replace(batch, frames=batch.frames[start : start + HALF], audio=a)
        return replace(packet, end=child, item=replace(item, batch=b))

    return piece(0, head), piece(HALF, packet.end)


class Policy:
    def __init__(self, r, limits):
        if r.look != 7 or not r.allow_replacement or r.receipt_gate or r.max_listen:
            raise ValueError("Require ordinary 16+7 stream")
        self.r = r
        self.progress = r.receipt_gate = ReceiptGate()
        self.limits = limits
        self.plan = r._plan
        self.original = r._request
        self.chosen = []
        self.started = False
        r._request = self.request
        r._plan = self.claim

    def request(self, parent, audio, speech):
        req = self.original(parent, audio, speech)
        if speech:
            self.started = True
        if not isinstance(parent, Cursor):
            return req
        child = req.children[0]
        children = [Cursor(child.token, child.position, parent.origin)]
        if not speech and parent.front:
            children.append(
                Cursor(next(self.r.serial), child.position + STEP * FS, parent.origin)
            )
        return replace(req, children=tuple(children))

    def claim(self):
        plan = self.plan()
        r = self.r
        b = r.worker.buffer
        if (
            not plan
            or not plan[1]
            or plan[2]
            or self.started
            or self.chosen
            or not r.sent.position
            or b.position
            or not ready(b, (STEP + r.look) * FS)
            or not r.queue
            or len(r.queue) >= MAX_PENDING
            or r.worker.arrivals.epoch != b.epoch
            or any(p.item.speech_samples for p in r.queue)
        ):
            return plan
        edge = plan[0]
        now = time.monotonic()
        onset = r.worker.arrivals.times.get(1)
        if onset is None or now < onset or not self.progress.stable(now):
            return plan
        if edge.position < (FIRST + 32 + STEP) * FS:
            return plan
        until = (edge.position - HOP - r.published) / RATE - (now - self.progress.at)
        reserve, total = self.limits
        if until < reserve or (b.receiving and until + now - onset < total):
            return plan
        for index, p in enumerate(r.queue):
            if p.end == edge:
                # Every pre-response interval after warm-up was produced
                # by a paired front evaluation. Use its observed cost to
                # cover a 120 ms hiccup, send lead and encoder slack.
                if (
                    self.limits in (LIMITS["shiftD"], LIMITS["shiftF"])
                    and until < p.item.batch.compute_seconds + 0.34
                ):
                    return plan
                a, z = divide(p, next(r.serial))
                r.queue[index] = a
                r.queue.insert(index + 1, z)
                r.changed.set()
                tick = a.end.position // FS
                r._log("divide_idle", tick=tick, advance=HALF, slack=until)
                self.chosen.append((tick, 0, until))
                return a.end, True, 0
        return plan
