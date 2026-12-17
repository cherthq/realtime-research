"""A spatially restricted chroma residual. Only the measurement moves."""

import torch
from torch.nn import functional as F

from phase3.photometry import Joint
from phase3.portrait import luma

from .face_policy import ABLATIONS, PROTECTED, SETTINGS


def protect(point, origin, diameter):
    """Pass the full chroma weight at the eyes, taper to zero above the lips."""
    t = ((point[..., 1] - origin[1]) / diameter - 0.14) / 0.36
    u = t.clamp(0, 1)
    return 1 - u.square() * (3 - 2 * u)


def sustained(residual, step):
    """One gain per position. Never cross an already committed interval.

    Test for a coherent color change on exactly one scheduled half. Fit
    gain, never a motion-aligned appearance template. Multiply the current
    coefficient so that a motion edge or a lip exclusion remains zero.
    """
    if (
        step not in (1, 16)
        or residual.ndim != 4
        or residual.size(1) != 3
        or residual.size(0) not in (16, 32)
    ):
        raise ValueError("Need half or full display blocks")
    blocks = residual.unflatten(0, (-1, step))
    signal = blocks.mean(1, keepdim=True).abs().amax(2, keepdim=True)
    # RGB code values. Full strength at three codes, off for <=1.
    t = ((signal - 1) / 2).clamp(0, 1)
    return (blocks * (t.square() * (3 - 2 * t))).flatten(0, 1)


class FaceColor(Joint):
    """Share the face transform with Joint and never change recurrent state."""

    def __init__(self, start, region, *, mode):
        super().__init__(start, region)
        if mode not in SETTINGS:
            raise ValueError("Unknown chroma policy")
        self.mode = mode
        y, x = torch.meshgrid(self.y + self.my, self.x + self.mx, indexing="ij")
        self.address = torch.stack((x + 0.5, y + 0.5), dim=-1)[None]
        self.scale = start.new_tensor([2 / 64, 2 / 48], dtype=torch.float32)

    def local(self, low, tint, fit, mode, linear=None):
        patch, rotate, weighted = ABLATIONS.get(
            "equal3" if mode in PROTECTED else mode, (5, False, True)
        )
        dx, dy, confidence, _ = fit
        gate = ((confidence - 0.37) / 0.32).clamp(0, 1)
        if mode == "stationary":
            dx, dy = dx * 0, dy * 0
        # Fit a broad, zero-luma residual after the existing color ramp.
        point = self.address - torch.stack((dx, dy), -1)[:, None, None]
        if rotate:
            if linear is None or linear.shape != (len(low), 2):
                raise ValueError("Missing scale and roll")
            # Invert the estimated similarity around the calibrated origin.
            a, b = (v[:, None, None] for v in linear.unbind(-1))
            a = a + 1
            center = self.origin / 8
            x, y = (point - center).unbind(-1)
            inv = 1 / (a.square() + b.square()).clamp_min(0.25)
            point = (
                center
                + torch.stack((a * x + b * y, a * y - b * x), -1) * inv[..., None]
            )
        pos = point * self.scale - 1
        ref = F.grid_sample(
            self.tint.anchor.expand_as(low),
            pos,
            padding_mode="border",
            align_corners=False,
        )
        delta = ref - low
        y = (delta * self.tint.luma_weights).sum(1, keepdim=True)
        w = 1 / (1 + (y / 32).square()) if weighted else torch.ones_like(y)
        total = F.avg_pool2d(
            torch.cat((w, w * (delta - y - tint)), 1),
            patch,
            1,
            patch // 2,
            count_include_pad=False,
        )
        change = total[:, 1:] / (total[:, :1] + 0.12)
        peak = change.abs().amax(1, keepdim=True)
        limit, knee, scale = SETTINGS[mode]
        bound = limit / peak.clamp_min(limit)
        if knee:
            bound = bound * (1 - knee / peak.clamp_min(knee)).clamp_min(0)
        u = (self.x - dx[:, None]) / (1.14 * self.v * scale)
        v = (self.y - dy[:, None]) / (1.32 * self.v * scale)
        if mode == "above":
            v = v + 1.25
        t = (1 - u.square()[:, None, :] - v.square()[:, :, None]).clamp(0, 1)
        weight = gate[:, None, None] * (t.square() * (3 - 2 * t))
        if mode in PROTECTED:
            weight = weight * protect(point, self.origin / 8, self.v)
        field = change * bound * weight[:, None]
        if mode in ("sustain", "spatial"):
            return sustained(field, 16 if mode == "sustain" else 1)
        return field

    def maps(self, low, guide):
        level = luma(low)
        fit, linear = self.transform(level, guide)
        light = self.light_at(level, *fit)[:, None]
        tint = self.tint.chroma(low)
        return light + tint + self.local(low, tint, fit, self.mode, linear)
