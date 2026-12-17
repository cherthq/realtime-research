"""Causal signal completion at the visual encoder only, never at playback."""

from unittest.mock import patch
from weakref import ref

import numpy as np

from .context_map import ShortContext
from .isolate import Isolate

LOOK = {"joint": 7, "omit6": 6, "omit5": 5, "omit3": 3, "mirror3": 3, "pitch3": 3}
SAMPLES = 1920  # 40 ms at 48 kHz


def periodic(source):
    """Find the strongest normalized match in the last 29 ms, or decline."""
    window = 576  # 12 ms
    lo, hi = 120, 800
    data = source[-(window + hi) :].astype(np.float64)
    y = data[-window:]
    target = y - y.mean()
    power = target @ target
    if power < window * 60**2:
        return None
    scores = np.correlate(data, target, mode="valid")[: hi - lo + 1]
    sums = np.cumsum(np.r_[0, data])
    energy = np.cumsum(np.r_[0, data * data])
    norm = energy[window:] - energy[:-window]
    norm -= (sums[window:] - sums[:-window]) ** 2 / window
    scores /= np.sqrt(np.maximum(norm[: len(scores)] * power, 1.0))
    i = int(scores.argmax())
    return hi - i if scores[i] >= 0.65 else None


def extend(x, method):
    """Predict only the missing conditioning tail. Hold no cross-request state."""
    if x.shape != ((16 + LOOK[method]) * SAMPLES,) or x.dtype != np.int16:
        raise ValueError("Expected only the real, bounded waveform")
    if method == "joint":
        return x
    result = np.zeros(23 * SAMPLES, np.int16)
    result[: len(x)] = x
    tail = result[len(x) :]
    if method == "pitch3":
        length = periodic(x)
        if length is None:
            return result
        data = np.resize(x[-length:], len(tail))
    elif method == "mirror3":
        data = x[-len(tail) :][::-1]
    else:
        return result
    envelope = np.linspace(1, 0, len(tail))
    tail[:] = np.rint(data * envelope**2).astype(np.int16)
    return result


COORDINATES = {k: (v, 0, 0) for k, v in LOOK.items()}


class Completion(ShortContext):
    methods = tuple(LOOK)
    grid = COORDINATES

    def configure(self, runner, arm):
        super().configure(runner, arm)
        base = runner.render

        def bounded(x, *args, **kwargs):
            signal = extend(x, arm)
            with patch.object(runner, "look", 7):
                return base(signal, *args, **kwargs)

        runner.render = bounded

    def verify(self):
        return {"ordinary": self.normal.stats(), "ticks": LOOK}


# Separate the amortized 16-tick decision from the model's native
# 32-tick field of view. This tail never enters the playout track.
BODY = ("joint", "pastTail", "reverseTail", "shortTail", "voicedTail", "fullCue")


def condition(pcm, method):
    if (
        pcm.shape != (23 * SAMPLES,)
        or pcm.dtype != np.int16
        or method not in BODY[1:-1]
    ):
        raise ValueError("A causal draft requires exactly 23 received ticks")
    tail = pcm[-16 * SAMPLES :]
    if method == "reverseTail":
        tail = tail[::-1]
    elif method == "shortTail":
        tail = np.resize(pcm[-7 * SAMPLES :], 16 * SAMPLES)
    elif method == "voicedTail":
        segment = pcm[-4 * SAMPLES :].astype(np.float32)
        if np.mean(segment**2) < 100**2:
            tail = np.zeros_like(tail)
    return np.concatenate((pcm, tail))


class DraftSignal(Isolate):
    methods = BODY

    def load(self, data, who):
        return {"oracle": "fullCue"}

    def configure(self, runner, arm):
        if arm not in BODY or runner.look != 7 or runner.step != 16:
            raise ValueError("Unexpected caller context")
        length = 23 if arm == "fullCue" else 7
        runner.look = length
        owner = ref(runner)
        original = runner.render.__func__

        def call(pcm, *args, **kwargs):
            r = owner()
            left = len(r.cursor.pcm)
            expected = 7 if left else length
            if (
                left not in (0, 16 * SAMPLES)
                or r.look != expected
                or pcm.shape != ((16 + expected) * SAMPLES,)
            ):
                raise ValueError("Leaked future information or missing packet")
            self.calls[arm, expected] += 1
            if left or arm in ("joint", "fullCue"):
                result = original(r, pcm, *args, **kwargs)
            else:
                with patch.object(r, "look", 23):
                    result = original(r, condition(pcm, arm), *args, **kwargs)
            if left:
                if len(r.cursor.pcm):
                    raise ValueError("Uncommitted second half")
                r.look = length
            else:
                if not np.array_equal(r.cursor.pcm, pcm[: 16 * SAMPLES]):
                    raise ValueError("Provisional PCM in the committed prefix")
                r.look = 7
            return result

        runner.render = call
