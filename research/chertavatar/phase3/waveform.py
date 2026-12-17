"""PCM fixture shared by full-rate generation and CPU review."""

import numpy as np
from inputs import ASSETS, digest

FS = 1920
TRACK = "c91acf965094f0c38e32ea7d95d0e0b0e51ee0e30ebbe1d34e0fb3bd2eaa1951"


def waveform(n):
    source = ASSETS / "drift.pcm"
    if digest(source) != TRACK:
        raise ValueError("Expected the fixed drift test recording")
    raw = np.fromfile(source, dtype="<i2", count=160 * FS)
    if len(raw) != 160 * FS:
        raise ValueError("Incomplete source")
    x = np.tile(raw, n // 5 + 2)[: (32 * n + 7) * FS]
    x[32 * FS * (n // 3) : 32 * FS * (n // 2)] = 0
    return x
