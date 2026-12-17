"""Give the symmetric VAE valid right-hand context between quarter blocks.

The first evaluation estimates the whole group from 8+7 ticks. The next
two evaluate only one video code each. Their unqueried hidden states are
zero-filled to satisfy the upstream sampler shape. These are not credible
future codes. Only change the transient VAE input; never commit a draft as
motion history, overwrite a model output, or condition a transformer on it.
"""

from dataclasses import dataclass

import numpy as np

GAINS = {"qLast": 0.0, "qMix": 0.5, "qDraft": 1.0}


@dataclass(frozen=True)
class Draft:
    codes: object
    epoch: int
    look: np.ndarray


class Support:
    """One use of the decoder. The cursor owns each surviving draft."""

    def __init__(self, method, epoch, observed, prior):
        if not (
            observed.ndim == 1
            and observed.dtype == np.int16
            and len(observed)
            and len(observed) % 15 == 0
        ):
            raise ValueError("Expected eight ticks and seven lookahead ticks")
        self.gain = GAINS[method]
        self.tick = len(observed) // 15
        self.epoch = epoch
        self.observed = observed
        self.prev = prior
        self.next = None

    def fill(self, z, start, end):
        if (
            z.ndim != 5
            or z.shape[2] != 8
            or start not in (0, 8, 16, 24)
            or end != start + 8
        ):
            raise ValueError("Only the warmed quarter-block path is supported")
        if start == 0:
            if self.gain:
                # Keep the two as-yet unneeded estimates. Clone, since graph
                # output addresses and other speculative branches are reused.
                self.next = Draft(
                    z[:, :, 6:].clone(),
                    self.epoch,
                    self.observed[8 * self.tick :].copy(),
                )
            return z
        if end == 32:
            return z

        # The last committed code and the new one are real samples.
        # Leave them and the original warm-up group completely untouched.
        first = 4 + end // 8
        y = z.clone()
        right = y[:, :, first:]
        right.copy_(z[:, :, first - 1 : first])
        d = self.prev
        if (
            self.gain
            and d is not None
            and d.epoch == self.epoch
            and (start == 16 or np.array_equal(d.look, self.observed[: 7 * self.tick]))
        ):
            candidate = d.codes[:, :, first - 6 :]
            if (
                right.shape != candidate.shape
                or right.dtype != candidate.dtype
                or right.device != candidate.device
            ):
                raise ValueError("Draft belongs to a different layout")
            if self.gain == 1:
                right.copy_(candidate)
            else:
                right.lerp_(candidate, self.gain)
            if start == 8:
                # All the audio used by the first evaluation is committed now.
                self.next = d
        return y
