"""A reproducible long-session workload with a fixed media clock."""

import numpy as np

FPS = 25
TICKS = 32
CYCLE = 25
CHECKS = (30, 60, 300, 600, 1800)


def count(seconds):
    if not (5 <= seconds <= 1800):
        raise ValueError("Use between 5 seconds and half an hour")
    return int(np.ceil(seconds * FPS / TICKS))


def sample(i, n):
    # Uniform clock sample plus dense five-block excerpts ending at each
    # milestone. Timings and hashes are kept for *all* blocks.
    marks = [count(t) - 1 for t in CHECKS if count(t) <= n] + [n - 1]
    full = i < 4 or any(0 <= m - i < 5 for m in marks)
    return np.arange(32) if full else np.arange(2, 32, 8)


def repeat_mix(x):
    from .sequence import FS

    if x.shape != ((24 * TICKS + 7) * FS,) or x.dtype != np.int16:
        raise ValueError("Expected the exact four-source track")
    return np.pad(x[: 24 * TICKS * FS], (0, TICKS * FS))


def audio(n, mixture=False):
    from phase3.waveform import FS, waveform

    if mixture:
        from .sequence import signal

        period = repeat_mix(signal(24, True))
    else:
        period = waveform(CYCLE)[: CYCLE * TICKS * FS]
    # Keep extra lookahead at the end. The waveform repeats, the AR state
    # and random number stream do not.
    return np.tile(period, n // CYCLE + 2)[: (TICKS * n + 7) * FS]
