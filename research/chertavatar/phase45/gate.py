"""Test two causal controls without changing the audio delivered to the avatar.

Both operate on the CHERT listening cue. The first splits localization in
solver time. The second reserves extra room around a voiced interval. The
caller can restore either packet and the decision stays local to that packet.
"""

import numpy as np

POLICIES = (
    "plain",
    "hold",
    "first",
    "last",
    "high",
    "low",
    "spare",
    "fade",
    "shift",
    "protect",
    "post",
)


def classify(x):
    if x.dtype != np.int16 or x.shape != (23, 1920):
        raise ValueError("Expected 16 frames of speech and 7 of allowed audio")
    return np.mean(x.astype("f") ** 2, axis=1) < 32768**2 * 10 ** (-48 / 10)


def mask(policy, profile, x, steps):
    if policy not in POLICIES or steps not in (2, 4):
        raise ValueError("Unrecognized listening rule")
    if profile not in ("quiet", "onset", "speaking"):
        raise ValueError("Unrecognized cue")
    quiet = classify(x)
    weights = np.zeros((steps, 2), np.float32)
    if policy == "plain" or profile == "quiet":
        return weights
    silent = np.all(quiet[:16].reshape(2, 8), axis=1)
    tail = int(np.cumprod(quiet[:8][::-1]).sum())
    if profile == "onset" and (not np.array_equal(silent, [False, True]) or tail < 4):
        return weights
    weights[:, silent] = 1.0
    if policy == "post":
        weights[:, 0] = 0.0
    if policy in ("spare", "protect", "fade"):
        # Require a gap on the right as well as on the left. A known
        # upcoming consonant in the permitted audio cancels the intervention.
        for j, b in enumerate((8, 16)):
            right = int(np.cumprod(quiet[b : b + 7]).sum())
            left = tail if j == 1 else 7
            margin = min(right, left)
            if policy == "fade":
                weights[:, j] *= min(margin / 6.0, 1.0)
            elif margin < (5 if policy == "protect" else 2):
                weights[:, j] = 0.0
    if policy == "first":
        weights[1:] = 0.0
    if policy == "last":
        weights[:-1] = 0.0
    if policy == "high":
        weights[steps // 2 :] = 0.0
    if policy == "low":
        weights[: steps // 2] = 0.0
    return weights
