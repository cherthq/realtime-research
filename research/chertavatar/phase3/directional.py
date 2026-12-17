"""A portrait-specific 5:4 filter with smooth orientation routing.

Estimate the filter once from the still. Only low-resolution local gradients,
never a previous prediction or a donor crop, steer the 25 pixel phases.
"""

import numpy as np

from . import detail


def descriptor(x):
    """Bilinear structure-tensor coordinates without angle bin boundaries."""
    if x.ndim != 2 or x.shape[1] != 64:
        raise ValueError("Expected one 8x8 source patch per row")
    p = x.reshape(-1, 8, 8).astype(np.float64)
    dx = (p[:, 2:6, 3:7] - p[:, 2:6, 1:5]) / 2
    dy = (p[:, 3:7, 2:6] - p[:, 1:5, 2:6]) / 2
    xx, xy, yy = [v.mean((1, 2)) for v in (dx * dx, dx * dy, dy * dy)]
    e = xx + yy
    return np.stack(
        [np.ones_like(e), e / (36 + e), (xx - yy) / (36 + e), 2 * xy / (36 + e)], axis=1
    )


def symmetric(coeff):
    """Average under the eight square symmetries, including the spin-2 rows."""
    if coeff.shape not in ((2, 25, 64), (4, 25, 64)):
        raise ValueError("Expected two or four bases")
    p = coeff.reshape(len(coeff), 5, 5, 8, 8)
    result = []
    for flip in (False, True):
        x = p[:, :, ::-1, :, ::-1] if flip else p
        for k in range(4):
            axis = (-1) ** k
            sign = np.array([1, 1, axis, -axis if flip else axis])[: len(coeff)]
            result.append(
                np.rot90(np.rot90(x, k, (1, 2)), k, (3, 4))
                * sign[:, None, None, None, None]
            )
    return np.mean(result, axis=0).reshape(coeff.shape)


def fit(pairs, *, orient, variance=1.0, asymmetric=False):
    """Joint ridge solution for the residual. Preserve DC and, by default, ramps.

    Treat the steering signal as fixed in the noise regularizer. The L1 bound
    is conservative for all gradient orientations, even outside calibration.
    """
    if asymmetric and orient:
        raise ValueError("The asymmetric lattice uses scalar steering")
    if not pairs or not 0 <= variance <= 9:
        raise ValueError("Need pairs and bounded assumed noise")
    parts = 4 if orient else 2
    base = detail.cubic()
    basis = np.vstack([np.ones(64), np.indices((8, 8)).reshape(2, -1)])
    # A box kernel at a non-integral ratio can have off-center pixel
    # phases. Preserve constants but let the fit change the first moments.
    q, _ = np.linalg.qr(basis[:1].T if asymmetric else basis.T)
    project = np.eye(64) - q @ q.T
    gram = np.zeros((parts * 64, parts * 64))
    cross = np.zeros((parts * 64, 25))
    for low, target in pairs:
        if (
            low.ndim != 2
            or min(low.shape) < 24
            or any(x % 4 for x in low.shape)
            or target.shape != tuple(x // 4 * 5 for x in low.shape)
        ):
            raise ValueError("Expected a 4:5 calibration pair")
        a = detail.tiles(low[2:, 2:], 8, 4).reshape(-1, 64).astype(np.float64)
        b = detail.tiles(target, 5, 5)[1:-1, 1:-1].reshape(-1, 25).astype(np.float64)
        z = descriptor(a)[:, :parts]
        f = (z[:, :, None] * (a @ project)[:, None, :]).reshape(len(a), -1)
        gram += f.T @ f + variance * np.kron(z.T @ z, project)
        cross += f.T @ (b - a @ base.T) - variance * np.kron(
            z.sum(0)[:, None], project @ base.T
        )
    ridge = max(1e-6, 0.05 * np.trace(gram) / len(gram))
    co = np.linalg.solve(gram + np.eye(len(gram)) * ridge, cross).T
    correction = co.reshape(25, parts, 64).transpose(1, 0, 2) @ project
    if asymmetric:
        # Axis exchange preserves the actual averaging lattice. Reflections
        # and 90 degree rotations would average out its subpixel shifts.
        grid = correction.reshape(parts, 5, 5, 8, 8)
        correction = 0.5 * (
            correction + grid.transpose(0, 2, 1, 4, 3).reshape(correction.shape)
        )
    else:
        correction = symmetric(correction)
    # The orientation vector has length at most the strength. Every mix
    # lies between the flat filter and one fully active oriented filter.
    active = np.abs(correction[0] + correction[1]) + np.linalg.norm(
        correction[2:], axis=0
    )
    bound = max(np.abs(correction[0]).sum(1).max(), active.sum(1).max())
    correction *= min(1.0, 0.65 / max(bound, 1e-8))
    if not np.isfinite(correction).all():
        raise ValueError("Unstable regression")
    correction[0] += base
    return correction


def predict(x, bank):
    """Enlarge luma or RGB in intensity units, with a common luma gate for color."""
    import torch
    import torch.nn.functional as F

    gray = x.ndim == 3
    if not gray and (x.ndim != 4 or x.shape[1] != 3):
        raise ValueError("Expected T x H x W or T x 3 x H x W")
    if not x.is_floating_point() or any(t % 4 for t in x.shape[-2:]):
        raise ValueError("Expected intensity on a 4-pixel lattice")
    if bank.shape not in ((2, 25, 64), (4, 25, 64)):
        raise ValueError("Invalid filter bank")
    pixels = F.pad(
        x.float()[:, None] if gray else x.float(), (2, 2, 2, 2), mode="replicate"
    )
    if gray:
        p = pixels
    else:
        r, g, b = pixels.split(1, dim=1)
        p = 0.299 * r + 0.587 * g + 0.114 * b
    dx = (p[:, :, 2:-2, 3:-1] - p[:, :, 2:-2, 1:-3]) * 0.5
    dy = (p[:, :, 3:-1, 2:-2] - p[:, :, 1:-3, 2:-2]) * 0.5
    xx, xy, yy = F.avg_pool2d(torch.cat((dx * dx, dx * dy, dy * dy), dim=1), 4).split(
        1, dim=1
    )
    e = xx + yy
    parts = len(bank)
    n, channels, h, w = pixels.shape
    fields = F.conv2d(pixels.reshape(-1, 1, h, w), bank.reshape(-1, 1, 8, 8), stride=4)
    fields = fields.view(n, channels, parts, 25, *e.shape[-2:]).unbind(2)
    residual = e[:, None] * fields[1]
    if parts == 4:
        residual = (
            residual + (xx - yy)[:, None] * fields[2] + (2 * xy)[:, None] * fields[3]
        )
    result = F.pixel_shuffle(fields[0] + residual / (36 + e[:, None]), 5).squeeze(2)
    return result[:, 0] if gray else result
