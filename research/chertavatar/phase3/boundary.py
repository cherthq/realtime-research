"""Minimum-acceleration fade on the disagreement of overlapping VAE features.

Only the new half-window is influenced. No extra latency, re-encoding,
optical flow or future waveform. The old hidden activation belongs to the
chosen checkpoint, including when an unsent listening branch is replaced.
"""

import numpy as np


def curve(frames):
    """Keep the overlap correction fixed for two ticks, then ease to zero.

    Least squares in acceleration space. Solve once on the CPU. Only
    the residual field is regularized, never the avatar's own movement.
    """
    if not 1 <= frames <= 12:
        raise ValueError("A correction must fit inside one half-window")
    D = np.diff(np.eye(frames + 4), n=2, axis=0)
    rhs = -D[:, :2].sum(1)
    middle = np.linalg.lstsq(D[:, 2:-2], rhs, rcond=None)[0]
    return np.r_[1.0, middle]


def shift(previous, now, weights):
    """Copy the correction to the new features, from shared tick -1 onwards."""
    if previous.shape != now[:, :, :1].shape or weights.shape[2] >= now.shape[2]:
        raise ValueError("Bad overlap or no independent tail")
    width = weights.shape[2]
    delta = previous - now[:, :, :1]
    now[:, :, :width].addcmul_(delta, weights)


def split_shift(previous, now, short, long, mode):
    """Let the correction last longer on the wall than on a moving lip.

    Derive the split from the previous tick and this transaction only.
    Zero future samples and no extra denoiser evaluations are required.
    """
    from torch.nn.functional import avg_pool2d

    if not 0 < short.shape[2] < long.shape[2] < now.shape[2]:
        raise ValueError("Invalid correction horizons")
    delta = previous - now[:, :, :1]

    def spatial(x):
        return avg_pool2d(x.squeeze(2), 5, 1, 2, count_include_pad=False).unsqueeze(2)

    if mode == "band":
        steady = spatial(delta)
    elif mode == "motion":
        # Compare displacement within a window to the disagreement between
        # two reconstructions of the *same* tick at this location.
        def energy(x):
            return spatial(x.float().square().mean(1, keepdim=True))

        move = energy(now[:, :, 2:3] - now[:, :, :1])
        err = energy(delta)
        steady = delta * (err / (err + move + 1.0e-8)).to(delta.dtype)
    else:
        raise ValueError("Unknown overlap correction")
    now[:, :, : long.size(2)].addcmul_(steady, long)
    now[:, :, : short.size(2)].addcmul_(delta - steady, short)
