"""Move acoustic *conditioning* on the native latent clock.

Keep actual audiovisual presentation timestamps, clean history, random draws
and the speaking cue fixed. Select an earlier slice of the same causal
audio encoding. For shortened context, explicitly mask the unavailable
trailing samples before any prepare/encode operation can see them.
"""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from .sequence import FS

# displacement in 40 ms encoder ticks, unavailable *future* waveform ticks
TIMING = {
    "plain": (0, 0),
    "delay1": (1, 0),
    "delay2": (2, 0),
    "delay4": (4, 0),
    "mask2": (0, 2),
    "both1": (1, 1),
    "both2": (2, 2),
    "both4": (4, 4),
}


def view(track, start, trim):
    if trim not in (0, 1, 2, 4) or start < 0 or track.dtype != np.int16:
        raise ValueError("Bad packet clock")
    end = start + (23 - trim) * FS
    if end > len(track):
        raise ValueError("Early end")
    return np.pad(track[start:end], (0, trim * FS))


def align(codes, delay):
    if (
        codes.ndim != 4
        or codes.shape[0] != 1
        or codes.shape[2] < 71
        or delay not in (0, 1, 2, 4)
    ):
        raise ValueError("Expected 32 history, 32 current and 7 context ticks")
    if delay == 0:
        return codes
    new = codes.clone()
    new[:, :, 39:71].copy_(codes[:, :, 39 - delay : 71 - delay])
    return new


@contextmanager
def shift_packet_inputs(engine, delay):
    """Change only current conditioning in a measured two-packet block."""
    if delay not in (1, 2):
        raise ValueError("Expect the registered shifts")
    source = engine.audio_path
    calls = 0

    def shifted(audio, encoder):
        nonlocal calls
        calls += 1
        return align(source(audio, encoder), delay)

    with patch.object(engine, "audio_path", shifted):
        yield
    if calls != 2:
        raise ValueError("Expected one acoustic encoding per packet")


def pair(r, previous, x, i, arm):
    import fixed as f

    delay, trim = TIMING[arm]
    r.restore(previous)
    original = r.engine.audio_path
    marks = []

    def shifted(audio, encoder):
        marks.append(1)
        return align(original(audio, encoder), delay)

    def packet(side):
        start = (i * 32 + side * 16) * FS
        p = view(x, start, trim)
        y = r.render(p, 2, None)
        if len(marks) != side + 1:
            raise ValueError("Expected one acoustic encoding per packet")
        return y

    if not callable(original):
        raise TypeError("Prepare the audio path")
    with patch.object(r.engine, "audio_path", shifted):
        a, one = f.timed(packet, 0)
        b, two = f.timed(packet, 1)
    state = r.cursor.state
    if (
        r.cursor.position != (f.START + 32 * (i + 1)) * FS
        or r.cursor.kv
        or not np.array_equal(state[3], x[i * 32 * FS : (i + 1) * 32 * FS])
    ):
        raise ValueError("History or presentation clock mismatch")
    return np.concatenate([a, b]), one, two, {"delay": delay, "right": 7 - trim}
