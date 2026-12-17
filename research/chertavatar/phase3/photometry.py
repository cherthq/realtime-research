"""Separate motion from illumination before applying a local exposure shift.

The template Jacobian is fixed per portrait. The sampled coordinates are
used only for measuring drift. Pixels in the image are never resampled.
"""

import torch
import torch.nn.functional as F

from .portrait import Exposure, luma, luminance


class Register(Exposure):
    def __init__(self, start, region, *, robust=True):
        super().__init__(start, region)
        self.robust = robust
        x, y, diameter = region
        device = start.device
        self.sampling = torch.tensor([2 / 512, 2 / 384], device=device)
        self.origin = torch.tensor([x + 0.5, y + 0.5], device=device)
        self.diameter = diameter
        # One unit is the distance across the two outer eye corners.
        dy, dx = torch.meshgrid(
            torch.linspace(-0.36, 0.64, 25, device=device),
            torch.linspace(-0.72, 0.72, 33, device=device),
            indexing="ij",
        )
        self.grid = torch.stack([dx, dy], dim=-1)
        self.reference = self.sample(luminance(start[-1:], 4), self.grid[None])
        ref = self.reference.squeeze(0)
        gy, gx = torch.gradient(ref, spacing=(1 / 24, 1.44 / 32))
        # Tangent basis for translation, scale, roll and a constant bias.
        J = torch.stack(
            [gx, gy, gx * dx + gy * dy, gy * dx - gx * dy, torch.ones_like(gx) * 40],
            dim=-1,
        ).flatten(0, 1)
        w = torch.exp(-0.5 * ((dx / 0.5) ** 2 + ((dy - 0.1) / 0.36) ** 2))
        self.weights = w / w.sum()
        gram = J.T * self.weights.flatten()
        reg = torch.diag(J.new_tensor([12, 12, 24, 24, 0.5]))
        self.inverse = torch.linalg.solve(gram @ J + reg, gram)
        self.basis = torch.stack(
            [
                torch.ones_like(dx),
                torch.zeros_like(dx),
                dx,
                -dy,
                torch.zeros_like(dx),
                torch.ones_like(dx),
                dy,
                dx,
            ],
            dim=-1,
        ).reshape(-1, 4)

    def sample(self, image, positions):
        grid = (self.origin + positions * self.diameter) * self.sampling - 1
        return F.grid_sample(
            image, grid, mode="bilinear", padding_mode="border", align_corners=False
        ).squeeze(1)

    def displacement(self, rgb):
        return self.align(luminance(rgb), luminance(rgb, 4))

    def align(self, low, x):
        fit, _ = self.transform(low, x)
        return fit

    def transform(self, low, x):
        dx, dy, _, level = self.locate_luma(low)
        xy = torch.stack([dx, dy], dim=-1) / self.v
        a = torch.cat([xy, torch.zeros_like(xy)], dim=1)
        # A bounded local linearization, never initialized from the last
        # frame. An interrupted call cannot leave a stale geometric state.
        for _ in range(3):
            pos = self.grid + (a @ self.basis.T).reshape(x.size(0), 25, 33, 2)
            error = self.sample(x, pos) - self.reference
            step = (error.flatten(1) @ self.inverse.T)[:, :4].clamp(-0.055, 0.055)
            a = a - step
        pos = self.grid + (a @ self.basis.T).reshape(x.size(0), 25, 33, 2)
        error = self.sample(x, pos) - self.reference
        mean = (self.weights * error).sum((1, 2))
        if self.robust:
            # Reweight strong residuals from blinks or partial occlusion.
            w = self.weights / (1 + ((error - mean[:, None, None]) / 12).square())
            mean = (w * error).sum((1, 2)) / w.sum((1, 2)).clamp_min(1e-4)
        return (a[:, 0] * self.v, a[:, 1] * self.v, level, -mean), a[:, 2:]

    def correction(self, rgb):
        return self.residual(*self.displacement(rgb))


class Bias(Register):
    """A scalar color-neutral offset across the image and a local residual.

    Estimate a low-frequency bias from the first view. Never copy texture
    or history pixels into the output, even when the head moves. Optional
    local averaging gives moving or occluded cells less influence.
    """

    def __init__(self, start, region, *, spatial):
        super().__init__(start, region, robust=False)
        self.spatial = spatial
        self.anchor = luminance(start[-1:])

    def correction(self, rgb):
        return self.light(luminance(rgb), luminance(rgb, 4))

    def light(self, low, high):
        return self.light_at(low, *self.align(low, high))

    def light_at(self, low, dx, dy, confidence, face):
        """Allow color and brightness to use the same registration."""
        error = self.anchor - low
        center = error.mean((2, 3), keepdim=True)
        gain = 0.85 * center
        if self.spatial:
            weights = 1 / (1 + ((error - center) / 8).square())
            total = F.avg_pool2d(
                torch.cat((weights, weights * error), 1),
                17,
                1,
                8,
                count_include_pad=False,
            )
            estimate = (total[:, 1:] + 0.25 * center) / (total[:, :1] + 0.25)
            gain = 0.6 * gain + 0.4 * estimate
        gain = gain.clamp(-16, 16)
        pos = torch.stack(
            [(self.mx + dx + 0.5) / 32 - 1, (self.my + dy + 0.5) / 24 - 1], dim=-1
        )
        at = F.grid_sample(
            gain, pos[:, None, None], padding_mode="border", align_corners=False
        ).flatten()
        local = self.residual(dx, dy, confidence, face - at)
        return (gain[:, 0] + local).clamp(-16, 16)

    def before_quantization(self, module, inputs, result):
        """Hook for the decoder's normalized, unpatchified RGB only."""
        if result.ndim != 5 or result.shape[:2] != (1, 3):
            raise ValueError("Unexpected video decoder output")
        rgb = result[0].permute(1, 2, 3, 0).float().add(1.0).mul_(127.5)
        updated = self.corrected(rgb)
        return updated.div_(127.5).sub_(1.0).permute(3, 0, 1, 2).unsqueeze(0)


class ColorMap(Bias):
    """Coarse opponent-color feedback, with no reference RGB replacement.

    Start from the same brightness correction as Bias. The extra update
    has zero luma before clipping. Large changes of pose downweight the
    local match. The full map is estimated at a fixed 64 x 48 resolution.
    """

    def __init__(self, start, region, *, reach=32.0):
        super().__init__(start, region, spatial=True)
        self.luma_weights = start.new_tensor(
            [0.299, 0.587, 0.114], dtype=torch.float32
        ).view(1, 3, 1, 1)
        self.still = self.planes(start[-1:])
        if not 0 < reach <= 32:
            raise ValueError("Use a finite chroma limit in (0, 32]")
        self.reach = reach

    @staticmethod
    def planes(rgb):
        stride = rgb.size(2) // 64
        return F.avg_pool2d(rgb.float().permute(0, 3, 1, 2), stride, stride)

    def opponent(self, rgb):
        delta = self.still - self.planes(rgb)
        change = (self.luma_weights * delta).sum(1, keepdim=True)
        tint = delta - change
        # Local matching is deliberately conservative on moving edges,
        # occlusions and small highlights. The only state is the start.
        weights = 1 / (1 + (change / 32.0).square())
        totals = F.avg_pool2d(
            torch.cat([weights, weights * tint], dim=1),
            9,
            1,
            4,
            count_include_pad=False,
        )
        est = totals[:, 1:] / (totals[:, :1] + 0.12)
        mag = est.abs().amax(1, keepdim=True)
        amount = (1 - 3.0 / mag.clamp_min(3)).clamp_min(0)
        return est * amount * (self.reach / mag.clamp_min(self.reach))

    def corrected(self, rgb):
        if rgb.shape[1:] != self.grid_size:
            raise ValueError("Recalibrate after changing input shape")
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            offset = self.correction(rgb)[:, None] + self.opponent(rgb)
            color = F.interpolate(
                offset, size=rgb.shape[1:3], mode="bilinear", align_corners=False
            )
            return rgb + color.permute(0, 2, 3, 1)


class TintGuard:
    """Correct broad casts on a stabilized decoder output, without re-lighting.

    The activation statistic is global, smooth and capped per cell. A
    single object entering the shot should not recolor a static portrait.
    Coordinates are not transferred from the reference, only a low-pass
    estimate of the signed change of opponent channels.
    """

    def __init__(self, start, *, size=5):
        if size not in (5, 9):
            raise ValueError("Expected one of the two tested windows")
        self.grid_size = start.shape[1:]
        if self.grid_size not in ((384, 512, 3), (480, 640, 3)) or len(start) == 0:
            raise ValueError("Recalibrate at the requested resolution")
        self.size = size
        self.anchor = ColorMap.planes(start[-1:])
        self.luma_weights = start.new_tensor(
            (0.299, 0.587, 0.114), dtype=torch.float32
        ).view(1, 3, 1, 1)

    def update(self, rgb):
        if rgb.shape[1:] != self.grid_size:
            raise ValueError("Unexpected color correction grid")
        return self.chroma(ColorMap.planes(rgb))

    def statistics(self, low):
        delta = self.anchor - low
        y = (delta * self.luma_weights).sum(1, keepdim=True)
        weight = 1 / (1 + (y / 42).square())
        pools = F.avg_pool2d(
            torch.cat([weight, weight * (delta - y)], 1),
            self.size,
            1,
            self.size // 2,
            count_include_pad=False,
        )
        local = pools[:, 1:] / (pools[:, :1] + 0.04)
        # One bounded broad-scale change acts as a confidence proxy.
        coarse = F.avg_pool2d(local, 9, 1, 4, count_include_pad=False)
        evidence = (
            coarse.abs().amax(1, keepdim=True).clamp_max(24).mean((2, 3), keepdim=True)
        )
        confidence = ((evidence - 4) / 4).clamp(0, 1)
        confidence = confidence.square() * (3 - 2 * confidence)
        return delta - y, weight, local, coarse, confidence

    def chroma(self, low):
        _, _, local, coarse, confidence = self.statistics(low)
        estimate = 0.85 * local + 0.15 * coarse
        # Keep hue direction when the effect reaches the safety limit.
        peak = estimate.abs().amax(1, keepdim=True)
        return estimate * (36 / peak.clamp_min(36)) * confidence

    def __call__(self, rgb):
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            offset = F.interpolate(
                self.update(rgb),
                size=rgb.shape[1:3],
                mode="bilinear",
                align_corners=False,
            )
            return (rgb + offset.permute(0, 2, 3, 1)).round_().clamp_(0, 255).byte()


class Joint(Bias):
    """One RGB pyramid, one interpolation and one quantization.

    Brightness and opponent-color adjustments use the same observed picture.
    The low-resolution maps, never the reference portrait, are upsampled.
    """

    def __init__(self, start, region):
        super().__init__(start, region, spatial=True)
        self.tint = TintGuard(start)

    def correction_maps(self, rgb):
        if rgb.shape[1:] != self.grid_size or rgb.dtype != torch.uint8:
            raise ValueError("Expected calibrated RGB bytes")
        # Reduce RGB once and reuse the result at both spatial scales.
        # Integer 512-grid sums divide by powers of two. At width 640
        # the factor five gives a very small rounding error.
        scale = rgb.size(2) // 128
        high = F.avg_pool2d(rgb.permute(0, 3, 1, 2).float(), scale, scale)
        low = F.avg_pool2d(high, 2, 2)
        return self.maps(low, luma(high))

    def maps(self, low, guide):
        return self.light(luma(low), guide)[:, None] + self.tint.chroma(low)

    def corrected(self, rgb):
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            maps = self.correction_maps(rgb)
            offset = F.interpolate(
                maps, size=rgb.shape[1:3], mode="bilinear", align_corners=False
            )
            return rgb + offset.permute(0, 2, 3, 1)


class Guided(Joint):
    """Isolate the saturation limit and local luminance guidance.

    Fit chroma residual against *current* luma in coarse cells, then
    evaluate it on the twice-finer guide. No high-frequency reference RGB
    is copied. The two treatments share the same activation mask.
    """

    def __init__(self, start, region, *, slope):
        super().__init__(start, region)
        self.slope = slope

    @staticmethod
    def up(x):
        return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

    def maps(self, low, guide):
        target, weights, local, coarse, confidence = self.tint.statistics(low)
        g = luma(low)
        light = self.light(g, guide)[:, None]
        if self.slope:
            # Weighted ridge fit, with a soft prior on high-contrast edges.
            terms = torch.cat(
                [
                    weights,
                    weights * g,
                    weights * g.square(),
                    weights * target,
                    weights * g * target,
                ],
                dim=1,
            )
            means = F.avg_pool2d(terms, 5, 1, 2, count_include_pad=False)
            norm = means[:, 0:1].clamp_min(1e-5)
            mu, m2, v, gv = (means[:, 1:] / norm).split([1, 1, 3, 3], 1)
            strength = norm / (norm + 0.04)
            a = (gv - mu * v) / ((m2 - mu.square()).clamp_min(0) + 18.0**2)
            a = F.avg_pool2d(a * strength, 3, 1, 1, count_include_pad=False)
            estimate = self.up(local - a * mu) + self.up(a) * guide
            coarse = self.up(coarse)
            light = self.up(light)
        else:
            estimate = local
        estimate = 0.85 * estimate + 0.15 * coarse
        peak = estimate.abs().amax(1, keepdim=True)
        return light + estimate * (64 / peak.clamp_min(64)) * confidence
