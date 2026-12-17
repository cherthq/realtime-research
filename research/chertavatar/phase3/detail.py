"""A locked 5:4 sub-pixel output layer for the existing 512 x 384 decoder.

Use a single reference image to estimate a small residual on top of Keys
cubic. This is a regularized linear fit, never a denoiser update. All 25
subpixel positions use a shared stride-four 8x8 support. The same filter
bank applies to each RGB channel and both sides of a rollback. Optionally
attenuate the temporal derivative of only the additional detail.
"""

from functools import lru_cache

import numpy as np


def cubic():
    """Five output samples per four input pixels, with half-pixel centers."""
    x = (np.arange(5) + 0.5) * 0.8 - 0.5
    d = np.abs(x[:, None] - np.arange(-2, 6))
    a = -0.75
    w = np.where(
        d <= 1,
        (a + 2) * d**3 - (a + 3) * d**2 + 1,
        np.where(d < 2, a * (d**3 - 5 * d**2 + 8 * d - 4), 0),
    )
    return np.einsum("ya,xb->yxab", w, w).reshape(25, 64)


def linear():
    """A lower frequency comparator at the same sub-pixel phases."""
    center = (np.arange(5) + 0.5) * 0.8 - 0.5
    weights = np.maximum(1.0 - np.abs(center[:, None] - np.arange(-2, 6)), 0)
    return np.einsum("ya,xb->yxab", weights, weights).reshape(25, 64)


def difference(now, previous, amount):
    """Damp only the change in the added detail, inside the same packet.

    Each pair contains (sharp, soft) predictions on the 8-bit intensity
    scale before rounding. Only the preceding unadjusted pair enters here.
    Absolute brightness differences above a few levels reduce the weight.
    """
    hi, low = now
    if previous is None:
        return hi
    hi0, low0 = previous
    change = hi - hi0
    return hi + amount * ((low - low0) - change) / (1.0 + (change * 0.20) ** 2)


def tiles(image, size, stride):
    from numpy.lib.stride_tricks import sliding_window_view

    return sliding_window_view(image, (size, size))[::stride, ::stride]


def symmetrize(weights):
    """Average equivalent orientations, reducing direction/phase bias."""
    kernel = weights.reshape(5, 5, 8, 8)
    variants = []
    for x in (kernel, kernel[:, ::-1, :, ::-1]):
        for k in range(4):
            variants.append(np.rot90(np.rot90(x, k, (0, 1)), k, (2, 3)))
    return np.mean(variants, axis=0).reshape(25, 64)


def fit(pairs, *, cap=0.55, noise_variance=0.0):
    """Pairs contain the low and high luma planes of the same portrait.

    Preserve the base response to constants and linear ramps. Limit the
    added L1 norm jointly across all phases to bound noise amplification.
    """
    if not 0 <= cap <= 0.8 or not pairs or not 0 <= noise_variance <= 9:
        raise ValueError("Require reference samples and bounded filter strength")
    base = cubic()
    basis = np.vstack([np.ones(64), np.indices((8, 8)).reshape(2, -1)])
    q, _ = np.linalg.qr(basis.T)
    project = np.eye(64) - q @ q.T
    covariance = np.zeros((64, 64))
    cross = np.zeros((64, 25))
    for low, high in pairs:
        if (
            low.ndim != 2
            or high.ndim != 2
            or min(low.shape) < 24
            or any(x % 4 for x in low.shape)
            or tuple(x // 4 * 5 for x in low.shape) != high.shape
        ):
            raise ValueError("Expect matching 4:5 luma planes")
        # Exclude borders from calibration. They use replicate padding during decode.
        src = tiles(low[2:, 2:], 8, 4).reshape(-1, 64).astype(np.float64)
        tgt = tiles(high, 5, 5)[1:-1, 1:-1].reshape(-1, 25).astype(np.float64)
        if not np.isfinite(src).all() or not np.isfinite(tgt).all():
            raise ValueError("Non-finite calibration data")
        delta = tgt - src @ base.T
        features = src @ project
        covariance += features.T @ features
        cross += features.T @ delta
        # Expected squared error from independent perturbations of low
        # pixels. Penalize the whole filter, not only its residual.
        if noise_variance:
            covariance += len(src) * noise_variance * project
            cross -= len(src) * noise_variance * (project @ base.T)
    penalty = max(1e-5, np.trace(covariance) * 0.05 / 64)
    correction = symmetrize(
        (project @ np.linalg.solve(covariance + np.eye(64) * penalty, cross)).T
    )
    scale = min(1.0, cap / max(1e-8, np.abs(correction).sum(1).max()))
    return base + scale * correction


@lru_cache(maxsize=3)
def fixed(variance=1.0):
    """One data-free alternative built from a seeded smooth random field."""
    from PIL import Image

    shape = (480, 640)
    white = np.random.default_rng(216).normal(size=shape)
    radial = sum(np.square(a) for a in np.ix_(*(np.fft.fftfreq(k) for k in shape)))
    envelope = np.exp(-2 * np.pi**2 * 0.8**2 * radial) / (radial + 1.0e-5) ** 0.65
    field = np.fft.ifft2(np.fft.fft2(white) * envelope).real
    y = (
        np.clip(128 + 48 * (field - field.mean()) / field.std(), 0, 255)
        .round()
        .astype(np.uint8)
    )
    target = Image.fromarray(y)
    pairs = [
        (np.asarray(target.resize((512, 384), k)), y)
        for k in (
            Image.Resampling.BICUBIC,
            Image.Resampling.LANCZOS,
            Image.Resampling.BILINEAR,
        )
    ]
    return fit(pairs, noise_variance=variance)


def calibrate(path, *, mixed=False, adaptive=False):
    """One pass on the current 640 x 480 reference, never on test frames."""
    from PIL import Image

    with Image.open(path) as reference:
        if reference.size != (640, 480):
            raise ValueError("5:4 renderer needs the original 640 x 480 reference")
        gray = reference.convert("L")
        target = np.asarray(gray)
        kernels = [Image.Resampling.BICUBIC, Image.Resampling.LANCZOS]
        if mixed:
            kernels.append(Image.Resampling.BILINEAR)
        pairs = [
            (np.asarray(gray.resize((512, 384), kernel)), target) for kernel in kernels
        ]
    if adaptive:
        from .directional import fit as fit_adaptive

        return fit_adaptive(pairs, orient=False, variance=0.0)
    return fit(pairs)


def constrain(bank, *, preserve_mean):
    """Constrain the two-filter readout once at setup, with no inference cost.

    Every subpixel within a 5x5 tile uses the same descriptor. Zero sum on
    both residual bases preserves the cubic group mean before quantization.
    Damping by half bounds the projected residual at the original L1 cap.
    """
    if bank.shape != (2, 25, 64) or not np.isfinite(bank).all():
        raise ValueError("Expected two finite filter bases")
    residual = bank.astype(np.float64, copy=True)
    base = cubic()
    residual[0] -= base
    if preserve_mean:
        residual -= residual.mean(axis=1, keepdims=True)
    residual *= 0.5
    residual[0] += base
    return residual


def project(image, weights):
    """CPU reference for a single 2-D plane. Same phase order as PixelShuffle."""
    if image.ndim != 2 or any(x % 4 for x in image.shape):
        raise ValueError("Use a complete 4x4 lattice")
    h, w = image.shape
    blocks = tiles(np.pad(image, 2, mode="edge"), 8, 4)
    result = blocks.reshape(-1, 64).astype(np.float32) @ weights.astype(np.float32).T
    return (
        result.reshape(h // 4, w // 4, 5, 5)
        .transpose(0, 2, 1, 3)
        .reshape(h // 4 * 5, w // 4 * 5)
    )


class OutputHead:
    """Inference only. No temporal buffering or extra lookahead."""

    def __init__(self, weights, device, *, temporal=False):
        import torch

        self.adaptive = weights.shape == (2, 25, 64)
        if self.adaptive and temporal:
            raise ValueError("Use one steering rule")
        if (weights.shape != (25, 64) and not self.adaptive) or not np.isfinite(
            weights
        ).all():
            raise ValueError("Invalid 25-phase filter")
        self.temporal = temporal
        filters = np.vstack((weights, linear())) if temporal else weights
        self.kernel = torch.as_tensor(filters, dtype=torch.float32, device=device).view(
            -1, 1, 8, 8
        )

    def __call__(self, video, *, normalized=False):
        import torch
        import torch.nn.functional as F

        if (
            video.ndim != 4
            or (not normalized and video.dtype != torch.uint8)
            or (normalized and not video.is_floating_point())
            or video.shape[-1] != 3
            or video.size(1) % 4
            or video.size(2) % 4
        ):
            raise ValueError("Expected a full 4x4 RGB lattice")
        t, h, w, _ = video.shape
        with torch.autocast(device_type=video.device.type, enabled=False):
            planes = video.permute(0, 3, 1, 2).reshape(t * 3, 1, h, w).float()
            if normalized:
                # Avoid quantizing to 8 bits a second time. The original
                # decoder tensor also feeds the unchanged worker readback.
                planes = planes.clamp(-1.0, 1.0) * 127.5
            if self.adaptive:
                from .directional import predict

                enlarged = predict(planes.view(t, 3, h, w), self.kernel.view(2, 25, 64))
            else:
                raw = F.conv2d(
                    F.pad(planes, (2, 2, 2, 2), mode="replicate"), self.kernel, stride=4
                )
                enlarged = F.pixel_shuffle(raw, 5)
            if self.temporal:
                if t not in (16, 32):
                    raise ValueError("Require one or two complete half-windows")
                # Shape the timeline before filtering. A paired idle decode
                # and an independent suffix must use the same support.
                groups = enlarged.reshape(-1, 16, 3, 2, h // 4 * 5, w // 4 * 5)
                hi, lo = groups.unbind(3)
                interior = difference(
                    (hi[:, 1:], lo[:, 1:]), (hi[:, :-1], lo[:, :-1]), 0.25
                )
                enlarged = torch.cat([hi[:, :1], interior], dim=1)
            if normalized:
                enlarged.add_(127.5)
            values = (
                enlarged.view(t, 3, h // 4 * 5, w // 4 * 5)
                .round_()
                .clamp_(0, 255)
                .byte()
            )
        return values.permute(0, 2, 3, 1).contiguous()
