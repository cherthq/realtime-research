"""The offline comparison timeline, in native 40 ms ticks."""

FPS = 25
BLOCK = 32
BLOCKS = 7
TICKS = BLOCK * BLOCKS
DEFAULT_CUT = 103
THRESHOLD = 0.08
MODELS = {
    "two": (
        "Two steps",
        "The distilled AvatarForever adapter. Fast reference for the other trials.",
    ),
    "four": (
        "Four steps",
        "Original AvatarForever with the four-step sampling schedule.",
    ),
    "stop": (
        "Quiet stop",
        "Split at the interruption. Switch a fully silent second half to listening and hide the next word during the silent block.",
    ),
    "prior": (
        "Earlier cue",
        "Apply the listening prompt one block before the natural speech restart near 1.55 s. Audio stays unchanged.",
    ),
    "strict": (
        "Strict history",
        "Compute history separately before rendering each block in two halves.",
    ),
    "temporary": (
        "Temporary history",
        "Share a working copy of attention history between the two halves of each block.",
    ),
    "anchor": (
        "Weak anchor",
        "Temporary history plus a 6% pull toward the first block at speech restarts. This short clip cannot establish long-term stability.",
    ),
}

# Earlier cue requires a scripted restart.
PROMPT_MODES = frozenset(MODELS).difference({"prior"})


def restart(cut):
    # One whole silent block follows the interrupted block.
    return (cut // BLOCK + 2) * BLOCK if cut else None


def gap_summary(gaps, cut):
    if not cut or len(gaps) < restart(cut):
        return None
    quiet = gaps[cut : restart(cut)]
    closed = next(
        (
            i
            for i in range(len(quiet) - 2)
            if all(v is not None and v < THRESHOLD for v in quiet[i : i + 3])
        ),
        None,
    )
    late = [v for v in quiet[8:] if v is not None]
    valid = sum(v is not None for v in quiet)
    return {
        "close_ms": None if closed is None else closed * 40,
        "open_pct": round(100 * sum(v > THRESHOLD for v in late) / len(late), 1)
        if late
        else None,
        "valid": valid,
        "ticks": len(quiet),
        "reopened": any(v is not None and v > THRESHOLD for v in quiet[closed + 3 :])
        if closed is not None and valid == len(quiet)
        else None,
    }


def timeline(pcm, cut, fs):
    import numpy as np

    if cut:
        pcm = np.concatenate(
            [
                pcm[: cut * fs],
                np.zeros((restart(cut) - cut) * fs, "<i2"),
                pcm[cut * fs :],
            ]
        )
    n = (TICKS + 7) * fs
    return np.pad(pcm[:n], (0, max(0, n - len(pcm))))


def signals(frames, pcm, previous=None):
    """Mean absolute RGB change on a fixed pixel grid and per-tick voice activity."""
    import numpy as np

    pixels = frames[:, ::4, ::4].astype(np.int16)
    first = pixels[0] if previous is None else previous
    delta = np.abs(np.diff(pixels, axis=0, prepend=first[None])).mean(axis=(1, 2, 3))
    motion = np.round(delta * (100 / 255), 3).tolist()
    if previous is None:
        motion[0] = None
    samples = pcm.reshape(len(frames), -1).astype(np.float32) / 32768
    active = np.mean(samples**2, axis=1) > 10 ** (-46 / 10)
    return {"motion": motion, "speech": active.tolist()}, pixels[-1].copy()
