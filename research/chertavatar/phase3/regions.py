"""Direct a second text read to spatially selected video queries.

No pixel blending or extra model calls. Each active position reads its own
ordinary prompt and a precomputed quiet alternative. Later layers can carry
the change outside the mask. Nothing here restricts the self-attention field.
"""

from dataclasses import dataclass

import numpy as np

# For transitions, locate the mouth once in the supplied still. The pause
# experiment instead locates it on an already generated closed-lip frame.
TRANSITION = ("mouthCue", "aboveCue", "outerCue", "halfCue")
# (quiet with imminent speech, quiet with no detected speech in the next
# seven ticks). A release changes the guidance gain, never the audio.
GAINS = {
    "softMouth": (0.5, 0.5),
    "firmMouth": (0.75, 0.75),
    "easeLead": (0.5, 1.0),
    "easeRest": (1.0, 0.5),
}
REGIONAL = (*TRANSITION, *GAINS)
DECREASE = ("joint0", "jointCue", "mouthCue", *GAINS)
PAUSE = ("nearRest", "aboveRest", "faceRest", "outerRest")
H, W = 12, 16


def maps(region):
    x, y, width = region
    if not (0 <= x < 512 and 0 <= y < 384 and 4 <= width < 256):
        raise ValueError("Missing or invalid mouth estimate")
    row, col = int(y // 32), int(x // 32)
    if not 4 <= row <= H - 2 or not 2 <= col <= W - 3:
        raise ValueError("Need both treatment and equal-area control inside the image")
    iy, ix = np.indices((H, W))
    # A band of 9 cells around the measured position, an equal-size band
    # shifted up by three rows, and their location-independent alternatives.
    near = ((abs(iy - row) <= 1) & (abs(ix - col) <= 1)).astype(np.float32)
    high = np.roll(near, -3, axis=0)
    lower = ((abs(iy - row + 1) <= 2) & (abs(ix - col) <= 2)).astype(np.float32)
    if high[-1].any() or near.sum() != 9 or lower.sum() != 25 or (near * high).any():
        raise ValueError("Overlapping or wrapped control")
    return {
        "mouthCue": near,
        "aboveCue": high,
        "outerCue": 1 - near,
        "halfCue": 0.5 + 0.5 * near,
        "nearRest": near,
        "aboveRest": high,
        "faceRest": lower,
        "outerRest": 1 - near,
    }


@dataclass(frozen=True)
class Anchor:
    """Immutable personalized mask from a single previously committed frame."""

    ready: int = 0
    bank: object = None

    def after(self, before, after, frames, locate, materialize):
        if after == 0:
            return Anchor()
        if before < 6 <= after:
            rec = locate(frames[-1])
            if rec is None:
                # Without a closed, visible mouth there is no target.
                return Anchor()
            return Anchor(after, materialize(rec))
        return self
