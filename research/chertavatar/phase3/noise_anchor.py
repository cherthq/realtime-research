"""Use just the noise of the final quiet warm-up, never a previous reply.

Diff-VF mixes first-clip and fresh Gaussian noise. Our second probe only
mixes the temporal mean across the four latents. There is no permutation,
extra sampling step or change to the random stream. The uncommitted
continuation and a replacement use the same fresh draw on each rewind.
"""

import math
from contextlib import contextmanager
from unittest.mock import patch

ARMS = ("balance", "repeatZ", "meanZ")
SHARED = 0.25
TOKENS = 4 * 12 * 16


def combine(current, anchor, method):
    if (
        current.shape != anchor.shape
        or current.ndim != 3
        or current.shape[1] % 4
        or current.dtype != anchor.dtype
    ):
        raise ValueError("Expected matching four-latent inputs")
    if method == ARMS[0]:
        return current
    fresh = current.float()
    residual = (math.sqrt(1 - SHARED) - 1) * fresh + math.sqrt(SHARED) * anchor.float()
    if method == "meanZ":
        # Orthogonal projection onto the constant temporal component.
        # Leave every orthogonal direction unchanged before BF16 conversion.
        a = fresh.unflatten(1, (4, -1))
        result = a + residual.view_as(a).mean(1, keepdim=True)
    elif method == "repeatZ":
        result = fresh + residual
    else:
        raise ValueError("Unregistered noise policy")
    return result.view_as(current).to(current.dtype)


def repetition(observations, silent):
    """Measure the extra correlation at one model block on paired endpoints only."""
    import numpy as np

    observations = np.asarray(observations, dtype=np.float64)
    silent = np.asarray(silent, dtype=bool)
    if observations.shape != (192, 3) or silent.shape != (192,):
        raise ValueError("Expected 24 blocks of eight measured samples")
    # One extra position for the finite difference. Never bridge a silent block.
    target = np.arange(10, len(silent))
    ok = ~silent.copy()
    ok &= np.isfinite(observations).all(axis=1)
    target = target[np.lib.stride_tricks.sliding_window_view(ok, 11).all(axis=1)]
    if len(target) < 112:
        raise ValueError("Too few active pairs")
    row = {"n": len(target)}
    for name, values in zip(("gap", "head", "shoulder"), observations.T, strict=True):
        if name == "gap":
            values = np.diff(values, prepend=0)
        for lag in (7, 8, 9):
            a, b = values[target], values[target - lag]
            if min(np.std(a), np.std(b)) < 1e-9:
                raise ValueError("Undefined lag correlation")
            row[f"{name}{lag}"] = np.corrcoef(a, b)[0, 1]
        row[f"{name}_delta"] = row[f"{name}8"] - 0.5 * (
            row[f"{name}7"] + row[f"{name}9"]
        )
    return row


class Prior:
    def __init__(self):
        self.reference = None
        self.warm = 0

    @contextmanager
    def use(self, method=None):
        import history

        fn = history.worker.noise_video_state
        packets = 0

        def draw(*args, **kwargs):
            nonlocal packets
            state, tools = fn(*args, **kwargs)
            packets += 1
            if method is None:
                self.warm += 1
                if self.warm != 3:
                    return state, tools
            z = state.latent
            if (
                z.ndim != 3
                or z.shape[:2] != (1, 3 * TOKENS)
                or kwargs["conditionings"]
                or kwargs.get("initial_latent") is not None
                or kwargs.get("noise_scale", 1.0) != 1.0
            ):
                raise ValueError("Only unconditional noise before history insertion")
            current = z[:, -TOKENS:]
            if method is None:
                self.reference = current.clone()
            elif self.reference is None:
                raise ValueError("Missing final warm-up")
            elif method != ARMS[0]:
                current.copy_(combine(current, self.reference, method))
            return state, tools

        with patch.object(history.worker, "noise_video_state", draw):
            yield
        if packets != (3 if method is None else 2):
            raise ValueError("Unexpected noise calls in one checkpoint block")
