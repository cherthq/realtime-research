"""Temporal support, signs and metrics for the color transport experiment."""

import numpy as np

TRIALS = ("tied2", "tied3", "tied4", "tied5")
FORKS = (10, 90, 130)
LENGTH = 3
GAINS = {name: (name, None) for name in ("luma", "blue", "green", "side", "split")}
GAINS.update(first=("split", 0), last=("split", 3))


def projection(base, up, down, goal, luminance):
    if (
        up.shape != down.shape
        or up.shape != base.shape
        or up.shape[1:] != goal.shape
        or up.ndim != 4
        or len(up) < 4
    ):
        raise ValueError("Unmatched image geometry")
    y = np.array([0.299, 0.587, 0.114])

    def target(x):
        v = (x @ y)[..., None]
        return np.broadcast_to(v, x.shape) if luminance else x - v

    g = target(goal)
    power = (g * g).sum()
    if not np.isfinite(power) or power <= 1e-6:
        raise ValueError("Invalid color target")
    response = target(0.5 * (up - down))
    scale = (response * g).sum(axis=(1, 2, 3)) / power
    even = target((up + down) * 0.5 - base)
    normalized = power / g.size
    return {
        "gain": float(scale.mean()),
        "early": float(scale[:4].mean()),
        "late": float(scale[-4:].mean()),
        "perpendicular": float(
            np.sqrt(
                np.square(response - scale[:, None, None, None] * g).mean() / normalized
            )
        ),
        "even": float(np.sqrt(np.square(even).mean() / normalized)),
    }
