"""Reproducible ten-minute speech, pause and early-stop schedule.

No caller content is synthesized. A cut only stops new conditioning. It
doesn't simulate the online state rollback, tested separately in pace.
"""

import hashlib

import numpy as np

BLOCKS = 469
FRAMES = BLOCKS * 32
FS = 1920
PAUSES = ((72, 96), (210, 228), (366, 390))
CLIPS = (0, 89, 222, 308, 384, BLOCKS - 6)
ARMS = ("balance", "joint")
SEED = 749321
WINDOW = 16
SPAN = 4


def schedule(waves):
    """Fill non-pause intervals with all four source clips, without labels."""
    if len(waves) != 4 or any(
        x.ndim != 1 or x.dtype != np.int16 or len(x) < FS * 80 for x in waves
    ):
        raise ValueError("Four verified mono PCM16 clips of at least 3.2 s required")
    rng = np.random.default_rng(SEED)
    pcm = np.zeros(FS * (FRAMES + 7), dtype="<i2")
    plan = []
    for start, end in zip(
        (0, *(b for _, b in PAUSES)), (*(a for a, _ in PAUSES), BLOCKS), strict=True
    ):
        pos, stop = start * 32, end * 32
        while pos + 20 < stop:
            idx = int(rng.integers(len(waves)))
            wave = waves[idx]
            requested = int(rng.integers(23, 76)) if len(plan) % 5 == 3 else 170
            ticks = min(len(wave) // FS, requested, stop - pos)
            part = wave[: ticks * FS].copy()
            if len(part) < len(wave):
                part[-144:] = np.rint(part[-144:] * np.linspace(1, 0, 144))
            pcm[pos * FS : (pos + ticks) * FS] = part
            plan.append(
                {
                    "input": idx,
                    "at": pos,
                    "ticks": ticks,
                    "short": requested < 170,
                    "nonzero": int(np.count_nonzero(part)),
                }
            )
            pos += ticks + int(rng.integers(6, 68))
    if {p["input"] for p in plan} != set(range(4)) or not pcm.any():
        raise ValueError("Incomplete mixture")
    return pcm, plan


def signature(pcm):
    if pcm.dtype != np.int16 or pcm.shape != ((FRAMES + 7) * FS,):
        raise ValueError("Wrong audio clock")
    if np.any(pcm[FRAMES * FS :]) or any(
        np.any(pcm[a * 32 * FS : b * 32 * FS]) for a, b in PAUSES
    ):
        raise ValueError("Audio entered a protected listening interval")
    return hashlib.sha256(pcm).hexdigest()


def keep(tick, n=WINDOW):
    # Phase 1 warm-up ends at model tick 89. The running clock never restarts.
    return (np.arange(tick, tick + n) + 89) % 25 != 24


def collect(i):
    return any(a <= i < a + 6 for a in CLIPS)
