"""Private front-packet acoustic extension. Never route the tail to audible PCM."""

import numpy as np

from .sequence import FS

# Do not put these arms in the live controller. Joint and waveform oracles
# can make use of words that have not yet been received in a real conversation.
CAUSAL = ("echo", "reflect", "room")
OFFLINE = ("known", "complete")


def extend(prefix, arm, future=None):
    if prefix.shape != (23 * FS,) or prefix.dtype != np.int16:
        raise ValueError("Expected only the received 16+7 ticks")
    if arm in OFFLINE:
        if future is None or future.shape != (16 * FS,) or future.dtype != np.int16:
            raise ValueError("Offline extension needs the real 16-tick tail")
        return np.concatenate((prefix, future))
    if future is not None or arm not in CAUSAL:
        raise ValueError("A causal forecast never receives later speech")
    n = 16 * FS
    # Compute the activity decision in float64, without rounding sample values.
    energy = np.mean(np.square(prefix[-2 * FS :].astype(np.float64)))
    if energy < (32768.0 / 100) ** 2:
        return np.pad(prefix, (0, n))
    wave = prefix[-n:] if arm == "echo" else prefix[-n:][::-1]
    t = np.arange(n)
    weight = np.exp2(-t / (8 * FS)) * np.minimum(t / 240.0, 1.0)
    if arm == "room":
        weight *= 0.125
    tail = np.rint(wave * weight).astype(np.int16)
    return np.concatenate((prefix, tail))


def support(x, t, side, arm):
    """Never take an extra slice for a regular or forecast packet."""
    if side not in (0, 1):
        raise ValueError("Expected a front or rear packet")
    prefix = x[t : t + 23 * FS]
    if not side and arm in OFFLINE:
        return extend(prefix, arm, x[t + 23 * FS : t + 39 * FS])
    if not side and arm in CAUSAL:
        return extend(prefix, arm)
    return prefix
