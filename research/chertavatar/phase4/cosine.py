"""Pair Gaussian video inputs across grids without interpolation blur.

The low grid is already a complete draw. Extend its DCT basis with
independent coefficients orthogonal to that grid. Preserve the first
clean portrait code in every arm. Only the grid of random draws changes.
"""

import math

import numpy as np

SMALL = (12, 16)
CHANNELS = 128
PAIR = ("layout", "matched", "rotated")
SHIFTS = (3, 27)


def basis(n):
    if n < 1:
        raise ValueError("Positive grid size required")
    b = np.arange(n, dtype=np.float64)
    a = np.cos(np.pi / n * (b[:, None] + 0.5) * b)
    a *= math.sqrt(2 / n)
    a[:, 0] *= math.sqrt(0.5)
    return a


def lift(source, dest):
    if dest < source:
        raise ValueError("A smaller grid would discard low-frequency coefficients")
    return basis(dest)[:, :source] @ basis(source).T


def extend(low, fresh, *, rotated=False):
    """Return an orthogonal coupling and its shared residual on the last axes."""
    if low.shape[:-2] != fresh.shape[:-2] or low.ndim < 2:
        raise ValueError("Batch dimensions changed")
    h = lift(low.shape[-2], fresh.shape[-2])
    w = lift(low.shape[-1], fresh.shape[-1])
    if rotated:
        low = low[..., ::-1, ::-1]
    residual = fresh - h @ (h.T @ fresh @ w) @ w.T
    return (h @ low @ w.T) + residual, residual


def expand(d, seed, width, *, rotated=False):
    """Prepare only spatial draws. No waveform or reference features enter here."""
    if d.ndim != 5 or d.shape[1:] != (4, *SMALL, CHANNELS) or width not in (640, 768):
        raise ValueError("Unexpected source block or target grid")
    if np.any(d[0, 0]) or not np.isfinite(d).all():
        raise ValueError("Reference information in noise archive or invalid input")
    shape = (3 * width // 128, width // 32)
    low = np.moveaxis(d, -1, -3)
    detail = np.random.default_rng(seed + 134087).standard_normal(
        (*low.shape[:-2], *shape)
    )
    detail[0, 0] = 0
    enlarged, residual = extend(low, detail, rotated=rotated)
    return np.moveaxis(enlarged.astype(np.float32), -3, -1), residual


def error(real, low, residual, *, rotated):
    """Measure leakage again after the target BF16 rounding."""
    h = lift(low.shape[2], real.shape[2])
    w = lift(low.shape[3], real.shape[3])
    z = np.moveaxis(real, -1, -3)
    back = h.T @ z @ w
    target = np.moveaxis(low, -1, -3)
    if rotated:
        target = target[..., ::-1, ::-1]

    def relative(delta, x):
        return float(np.sqrt(np.sum(delta**2) / np.sum(x**2)))

    return relative(back - target, target), relative(
        z - h @ back @ w.T - residual, residual
    )
