"""Use exactly four recorded utterances, keeping all 160 ticks from each."""

import hashlib
import json

import numpy as np

FS = 1920
SOURCES = (37, 9, 13, 56)


def mix(sources):
    if len(sources) != 4:
        raise ValueError("Four different 6.4 second recordings required")
    y = np.zeros((24 * 32 + 7) * FS, dtype=np.int16)
    at = 0
    for offset, src in zip(SOURCES, sources, strict=True):
        if src.shape != (160 * FS,) or src.dtype != np.int16:
            raise ValueError("Do not stretch, crop or resample")
        at += offset * FS
        y[at : at + src.size] = src
        at += src.size
    if at != (24 * 32 - 13) * FS:
        raise ValueError("Unexpected trailing interval")
    return y


def signal(blocks, mixed=False):
    if not mixed:
        from phase3.waveform import waveform

        return waveform(blocks)
    if blocks != 24:
        raise ValueError("Combined track is exactly 24 blocks")
    from inputs import ASSETS, cases

    rows = cases()[::2]
    if len({r["pcm_sha"] for r in rows}) != 4:
        raise ValueError("Expected four different recorded tracks")
    return mix(
        [
            np.fromfile(
                ASSETS / "continuous" / r["source"] / "recorded.pcm", dtype="<i2"
            )
            for r in rows
        ]
    )


def series(track_dir, blocks):
    """Check the signal of each submitted job before pairing it to a face track."""
    from .landmarks import OLD

    roots = json.loads((track_dir / "complete.json").read_text())["arms"]
    terms = []
    for label in roots:
        if label in OLD:
            terms.append(False)
        else:
            job = label.split(":")[1]
            protocol = json.loads(
                (track_dir.parent / job / "protocol.json").read_text()
            )
            mixed = protocol.get("mixed", False)
            x = signal(blocks, mixed)
            if hashlib.sha256(x.tobytes()).hexdigest() != protocol["pcm"]:
                raise ValueError("Track and recorded audio differ")
            terms.append(mixed)
    if len(set(terms)) != 1:
        raise ValueError("Only compare one audio sequence at a time")
    return signal(blocks, terms[0])[: 32 * blocks * FS]
