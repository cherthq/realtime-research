"""Probe low-rank RGB control of the frozen 128-channel video VAE.

A decoder finite difference is specific to these weights. It does not
assume that image VAE color axes transfer to the video model. The three
columns below never touch the audio, reference or prompt.
"""

import numpy as np
import torch
from torch.nn import functional as F

CHANNELS = 128
EPS = 0.25
RIDGE = 0.015
LUMA = (0.299, 0.587, 0.114)
SOURCE = ("call03", "call04", "call06", "call09")
HOLD = ("call02", "call07", "call08", "call10")
SEED = 637211


def inverse(jacobians):
    """Minimum-energy latent displacement with a bounded condition number."""
    response = np.asarray(jacobians, dtype=np.float64)
    if (
        response.ndim != 3
        or not len(response)
        or response.shape[1:] != (CHANNELS, 3)
        or not np.isfinite(response).all()
    ):
        raise ValueError("Expected one 128 x RGB response per calibration")
    a = response.mean(0)
    sv = np.linalg.svd(a, compute_uv=False)
    if sv[-1] <= 0 or sv[0] > sv[-1] * 40:
        raise ValueError("Cannot separate three chromatic responses")
    gram = a.T @ a
    weights = np.linalg.solve(gram + np.eye(3) * RIDGE * np.trace(gram) / 3, a.T).T
    return weights.astype(np.float32), sv


def ensure(z):
    if (
        z.ndim != 5
        or z.shape[:2] != (1, CHANNELS)
        or z.shape[2] != 4
        or z.shape[3:] != (12, 16)
        or z.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError("Expect one 4:3 history group before patchification")


def mix(z, rgb, basis, *, max_rms=0.18):
    """Same residual across four latents, with an RMS cap in each cell."""
    ensure(z)
    if (
        rgb.shape != (1, 3, 12, 16)
        or basis.shape != (CHANNELS, 3)
        or not (0 < max_rms <= 0.3)
    ):
        raise ValueError("Invalid color field")
    with torch.autocast(z.device.type, enabled=False):
        delta = (basis.float() @ rgb[0].float().reshape(3, -1)).view(
            1, CHANNELS, 1, 12, 16
        )
        rms = delta.square().mean(dim=1, keepdim=True).sqrt()
        delta = delta * (max_rms / rms.clamp_min(max_rms))
        return (z.float() + delta).to(z.dtype)


def target(name, device):
    """Opponents are zero-luma, with a peak channel change of eight counts."""
    x = torch.ones(1, 3, 12, 16, dtype=torch.float32, device=device)
    if name == "luma":
        return 8 * x
    if name not in ("green", "blue", "side", "split"):
        raise ValueError("Unknown direction")
    x[:, 1 if name != "blue" else 2] = -1
    x -= (x * x.new_tensor(LUMA).view(1, 3, 1, 1)).sum(1, keepdim=True)
    x *= 8 / x.abs().max()
    ramp = torch.linspace(0, 1, 16, device=device)
    if name == "side":
        x *= 1 - ramp
    if name == "split":
        x *= 1 - 2 * ramp
    return x


def feedback(z, rgb, guard, basis, strength, *, uniform=False):
    """Read only a *committed* group, never change a decoded picture."""
    if len(rgb) != 16 or not 0 <= strength <= 0.35:
        raise ValueError("Require the committed tail and a bounded correction")
    return from_maps(z, guard.update(rgb), basis, strength, uniform=uniform)


class SharedTint:
    """Reuse the picture layer's low-resolution estimate once, within this call."""

    def __init__(self, tint):
        self.tint = tint
        self.current = None

    def chroma(self, low):
        if self.current is not None:
            raise RuntimeError("Previous packet is still held")
        self.current = self.tint.chroma(low)
        return self.current

    def take(self):
        field, self.current = self.current, None
        if field is None:
            raise RuntimeError("No field was observed during this packet")
        return field


def from_maps(z, low, basis, strength, *, uniform=False):
    if low.shape != (16, 3, 48, 64) or not 0 <= strength <= 0.35:
        raise ValueError("Expected one fine-grid tint field per 512 picture")
    # The confidence is estimated on the current picture. Average over
    # time and reduce the correction to the motion grid without sampling
    # any future packet. The guard already caps chroma at 36 levels.
    shift = F.avg_pool2d(low.float().mean(0, keepdim=True), 4)
    if uniform:
        shift = shift.mean((2, 3), keepdim=True).expand_as(shift)
    shift = shift * strength
    return mix(z, shift, basis, max_rms=0.08), shift
