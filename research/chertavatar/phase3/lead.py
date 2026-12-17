"""Change *visual* conditioning only for digital silence before an utterance."""

import numpy as np


def limit_lookahead(x, live, ticks, samples):
    """Do not attenuate, move or discard a current PCM sample.

    At t+live any withheld samples are current again in the next
    transaction. Never modify the speech provider's input array.
    """
    stop = (live + ticks) * samples
    end = live * samples
    if not (live > 0 and samples > 0 and end <= stop <= len(x) and x.ndim == 1):
        raise ValueError("Invalid lookahead")
    if stop == len(x) or np.any(x[:end]) or not np.any(x[stop:]):
        return x
    result = x.copy()
    result[stop:] = 0
    return result
