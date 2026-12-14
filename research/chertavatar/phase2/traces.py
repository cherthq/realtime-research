"""Carve bounded audio-only replays from existing provider receipts.

No network, credentials or user recordings are required. Each private trace
contains mono PCM and arrival times, with time zero defined by the input marker.
"""

import hashlib
import itertools
import json
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Trace:
    marker: str
    chunks: tuple
    path_hash: str
    arrival_hash: str
    offset: float
    caller: np.ndarray | None = None
    answer_bounds: tuple[float, float] | None = None


def pulse_trace():
    """Transport fixture. A modulated tone with a pause, never a quality sample."""
    # 100 ms provider packets. Align the first loud packet 600 ms after the
    # trigger and leave 800 ms of captured silence at the end for turn closure.
    data = np.zeros(42 * 2400, dtype="<i2")
    for a, b in ((10, 21), (23, 34)):
        t = np.arange((b - a) * 2400) / 24000
        # Vary frequency and amplitude to expose a missing or replayed segment.
        y = np.cos(2 * np.pi * (146 * t + 42 * t**2))
        data[a * 2400 : b * 2400] = (5500 * y * np.sin(np.pi * t / 0.22) ** 2).astype(
            "<i2"
        )
    times = [(i - 4) / 10 for i in range(42)]
    return Trace(
        "synthetic trigger to first tone",
        tuple(zip(times, map(np.ndarray.tobytes, data.reshape(42, 2400)), strict=True)),
        hashlib.sha256(data.tobytes()).hexdigest(),
        hashlib.sha256(json.dumps(times).encode()).hexdigest(),
        0,
    )


def load(root, name):
    if name == "pulse":
        return pulse_trace()
    from inputs import digest

    folder = Path(root)
    caller = bounds = None
    if name in {"a", "b"}:
        d = folder / "facetime-pcm-20261204"
        pcm = d / "provider24.pcm"
        log = d / "receipt.json"
        record = json.loads(log.read_text())
        i = int(name == "b")
        start = record["actions"][i]["sent_s"]
        samples = np.fromfile(pcm, dtype="<i2")
        rows = [
            (p["received_s"], p["sample_start"], p["samples"])
            for p in record["packets"]
        ]
        label = "request to speak"
        lo, hi = start - 0.45, start + 4
    elif name in {"search", "math"}:
        d = folder / "v1-release-20261130/provider-clock-20261201"
        pcm = d / "provider.pcm"
        log = d / "arrivals.json"
        mike = np.pad(
            np.fromfile(d.parent / "docs-repair.pcm", "<i2")[60 * 48000 : 90 * 48000],
            (0, 10 * 48000),
        )

        assert (
            hashlib.sha256(mike).hexdigest()
            == json.loads((d / "contract.json").read_text())["microphone_sha256"]
        )
        limit = 12 if name == "search" else 20
        power = np.mean(mike[: limit * 48000].reshape(-1, 960).astype(float) ** 2, 1)
        start = float(
            (np.flatnonzero(power > (32768 * 10 ** (-46 / 20)) ** 2)[-1] + 1) * 0.02
        )
        samples = np.fromfile(pcm, dtype="<i2")
        rows = [
            (p["time"], p["sample"], p["samples"]) for p in json.loads(log.read_text())
        ]
        if name == "search":
            # The second acknowledgement starts after only 440 ms of quiet.
            # Include it, then stop before the response to the caller's correction.
            lo, hi = start - 0.45, 16.0
            label = "spoken request to search acknowledgement"
            caller = mike[5 * 48000 : round(start * 48000)]
        else:
            lo, hi = 19.3, 22.6
            label = "spoken arithmetic correction to direct answer"
            # Replay only the final question after the cancellation, from silence.
            caller = mike[round(16.8 * 48000) : round(start * 48000)]
            # Manually bracketed by listening to cropped PCM, not transcript
            # event times. Starts at 20.40 s ("That's"), followed by "five".
            if (
                digest(pcm)
                == "6437c9752e155a43173d035bce7469fc401a21a2994047c5f28c0caf271cf696"
            ):
                bounds = (0.28, 0.36)
    elif name == "answer":
        d = folder / "v1-release-20261130/fresh-sunset-origin-20261201"
        pcm = d / "provider.wav"
        log = d / "arrivals.json"
        protocol = json.loads((d / "protocol.json").read_text())
        assert digest(d / "input.pcm") == protocol["input_sha256"]
        start = protocol["question"]["voiced_end_sample_exclusive"] / 48000
        caller = np.fromfile(d / "input.pcm", "<i2")[5 * 48000 : round(start * 48000)]
        with wave.open(str(pcm)) as h:
            assert (
                h.getnchannels() == 1
                and h.getframerate() == 24000
                and h.getsampwidth() == 2
            )
            samples = np.frombuffer(h.readframes(h.getnframes()), "<i2")
        rows = [
            (p["elapsed_ms"] / 1000, p["sample_start"], p["samples"])
            for p in json.loads(log.read_text())
        ]
        # The provider started a false turn during a caller pause. Isolate the
        # restarted answer after the caller's last word. Do not score the false start.
        label = "spoken follow-up to restarted answer"
        lo, hi = 9.0, 16.9
    else:
        raise ValueError("Unknown recording")
    assert rows[0][1] == 0 and rows[-1][1] + rows[-1][2] == len(samples)
    assert all(
        r[1] + r[2] == n[1] and r[0] <= n[0] for r, n in itertools.pairwise(rows)
    )
    chunks = tuple(
        (t - start, samples[s : s + n].tobytes()) for t, s, n in rows if lo <= t < hi
    )
    assert chunks and chunks[0][0] > -1
    # Match the current LiveAgent 20 ms energy gate and 400 ms quiet timeout.
    # A clipped capture would leave the response open indefinitely.
    audio = np.frombuffer(b"".join(c[1] for c in chunks), "<i2")
    loud = np.flatnonzero(np.mean(audio.astype(float).reshape(-1, 480) ** 2, 1) > 48**2)
    if not len(loud) or len(audio) // 480 - loud[-1] - 1 < 20:
        raise ValueError(f"Need captured trailing quiet for {name}")
    if bounds is not None:
        first_packet = next(s for t, s, _ in rows if lo <= t < hi)
        if first_packet + int(loud[0]) * 480 != round(20.4 * 24000):
            raise ValueError("Answer annotation needs review")
    return Trace(label, chunks, digest(pcm), digest(log), start, caller, bounds)
