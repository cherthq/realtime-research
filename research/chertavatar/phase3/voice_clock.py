"""Activity on the repeating, digest-checked drift fixture only.

A deliberately blanked interval is not necessarily the full pause. Keep
sample indices in units of 1/25 s. A short low-energy closure inside a
spoken phrase is not itself an additional turn.
"""

import numpy as np

PERIOD = 160
DIGITAL = ((1, 23), (97, 160))
ENERGY = (
    (2, 10),
    (11, 17),
    (19, 23),
    (98, 112),
    (113, 125),
    (130, 134),
    (135, 142),
    (143, 145),
    (146, 152),
    (156, 160),
)


def mask(n, spans=ENERGY, *, padding=0):
    if n < 3 or int(n) != n or padding < 0:
        raise ValueError("Need an unambiguous source duration")
    ticks = np.arange(32 * n + padding)
    phase = ticks % PERIOD
    x = np.zeros(len(ticks), dtype=bool)
    for lo, hi in spans:
        if not 0 <= lo < hi <= PERIOD:
            raise ValueError("Invalid active range")
        x |= (phase >= lo) & (phase < hi)
    x[32 * (n // 3) : 32 * (n // 2)] = False
    return x


def inserted(n):
    return (32 * (n // 3), 32 * (n // 2))


def pause(n, spans=DIGITAL):
    """Maximal inactive interval containing the deliberately zeroed span."""
    left, right = inserted(n)
    x = mask(n, spans)
    start = np.flatnonzero(x[:left])
    end = np.flatnonzero(x[right:])
    if len(start) == 0 or len(end) == 0:
        raise ValueError("Missing activity next to pause")
    return int(start[-1] + 1), int(right + end[0])


def verify_signal(pcm, n):
    if pcm.dtype != np.int16 or pcm.shape != ((32 * n + 7) * 1920,):
        raise ValueError("Expected mono signed PCM at 48 kHz")
    frames = pcm.reshape(-1, 1920).astype(float)
    nonzero = np.any(frames, axis=1)
    activity = np.square(frames).mean(axis=1) >= 32768**2 * 10 ** (-42 / 10)
    if not np.array_equal(nonzero, mask(n, DIGITAL, padding=7)) or not np.array_equal(
        activity, mask(n, padding=7)
    ):
        raise ValueError("Voice markers do not match recording")
    return {
        "blocks": n,
        "inserted": inserted(n),
        "digital": pause(n),
        "energy": pause(n, ENERGY),
        "active": int(activity[: 32 * n].sum()),
    }


if __name__ == "__main__":
    import json

    from inputs import ROOT

    from .waveform import waveform

    windows = [verify_signal(waveform(n), n) for n in (24, 36, 240)]
    (ROOT / "complete.json").write_text(json.dumps({"windows": windows}))
