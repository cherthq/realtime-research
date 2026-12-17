"""Reuse only a consecutive prefix of privately prepared listener bitstreams."""

import json
from dataclasses import dataclass

import numpy as np
from realtime.contracts import FRAME_SAMPLES as FS
from realtime.streaming import GeneratedBatch
from research.chertavatar.phase2.stream import Paired

from phase3.cadence import play


@dataclass(frozen=True)
class Code:
    start: int
    end: int
    metrics: dict
    payload: bytes
    last: np.ndarray


@dataclass(frozen=True)
class Cached(GeneratedBatch):
    owner: object
    code: Code


@dataclass(frozen=True)
class Previous:
    owner: object
    end: int
    last: np.ndarray


class Writer:
    def __init__(self):
        self.encoder = None
        self.frames = 0

    def add(self, batch):
        a = batch.audio
        if (
            a.sample_start != self.frames * FS
            or a.response_id != "idle"
            or np.any(a.pcm)
            or np.any(a.lookahead)
        ):
            raise ValueError("Only commit successive silent opening packets")
        data, self.encoder = play(
            Paired(batch, 0, 0), self.encoder, True, "stream7", span=4
        )
        stop = 4 + int.from_bytes(data[:4], "big")
        header = json.loads(data[4:stop])
        if header["audioSize"] or header["speechSamples"] or any(header["speech"]):
            raise ValueError("Cannot reuse encoded sound")
        self.frames += len(batch.frames)
        last = self.encoder[0][0].copy()
        last.flags.writeable = False
        return Code(a.sample_start, self.frames * FS, header, data[stop:], last)


def encode(item, previous, h264, mode):
    """On divergence use a fresh IDR, never a stale codec or a foreign epoch."""
    b = item.batch
    a = b.audio
    if not isinstance(b, Cached):
        if isinstance(previous, Previous):
            previous = ((previous.last, None), None)
        return play(item, previous, h264, mode, span=4)
    c = b.code
    correct = previous is None and not c.start
    if isinstance(previous, Previous):
        correct = previous.owner is b.owner and previous.end == c.start
    if not (
        correct
        and h264
        and mode == "stream7"
        and a.sample_start == c.start
        and c.end == c.start + a.valid_samples
        and a.response_id == "idle"
        and not item.speech_samples
        and not np.any(a.pcm)
        and not np.any(a.lookahead)
    ):
        raise ValueError("Invalid prefix at the encoder")
    header = json.dumps(
        {
            **c.metrics,
            "mode": mode,
            "epoch": a.epoch,
            "ms": round(b.compute_seconds * 1000, 1),
            "response": item.response_start,
        },
        allow_nan=False,
    ).encode()
    return len(header).to_bytes(4, "big") + header + c.payload, Previous(
        b.owner, c.end, c.last
    )
