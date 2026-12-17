"""One bounded exposure residual at the end of the decoder.

A single rough portrait region comes from setup. Re-localize the warm-up
template independently for each candidate frame. There are no future
frames, accumulated flow fields or image-space warps to undo on rollback.
"""

import torch
import torch.nn.functional as F


def luminance(rgb, scale=8):
    """Average groups of pixels along each axis before measuring a match."""
    if (
        rgb.dtype not in (torch.uint8, torch.float32)
        or rgb.ndim != 4
        or rgb.shape[1:] not in ((384, 512, 3), (480, 640, 3))
        or scale not in (4, 8)
    ):
        raise ValueError("Expected one of the two measured 4:3 RGB grids")
    # Keep all reference coordinates in 512 x 384 units. Both spatial
    # reductions have integral strides on both tested render sizes.
    scale = scale * rgb.shape[2] // 512
    planes = F.avg_pool2d(rgb.permute(0, 3, 1, 2).float(), scale, scale)
    return luma(planes)


def luma(planes):
    return (
        planes[:, 0:1] * 0.299 + planes[:, 1:2] * 0.587 + planes[:, 2:3] * 0.114
    ) - 128.0


class Exposure:
    """Track a coarse reference patch, with zero effect on weak matches.

    Region is (eye midpoint x, eye midpoint y, distance between the two
    outer eye corners) in 512x384 coordinates. Use one instance per call.
    No per-frame face detector or identity model runs during generation.
    """

    def __init__(self, start, region):
        self.grid_size = start.shape[1:]
        if len(region) != 3 or not all(isinstance(v, int) for v in region):
            raise ValueError("Expected a coarse integer reference region")
        x, y, diameter = region
        if not (0 <= x < 512 and 0 <= y < 384 and 40 <= diameter <= 180):
            raise ValueError("Out-of-range portrait geometry")
        self.mx = round(x / 8 - 0.5)
        self.my = round((y + 0.13 * diameter) / 8 - 0.5)
        self.span = max(round(0.57 * diameter / 8), 3)
        self.px = round(0.6 * diameter / 8)
        self.v = diameter / 8
        if not (
            self.span <= self.mx < 64 - self.span
            and self.span <= self.my < 48 - self.span
        ):
            raise ValueError("Calibrate from a complete portrait")

        def axis(first, last):
            return torch.arange(first, last, device=start.device, dtype=torch.float32)

        ref = self.patch(luminance(start[-1:]), 0)[0, 0]
        z = axis(-self.span, self.span + 1) / self.v
        g = torch.exp(-0.5 * ((z / 0.335) ** 2 + (z[:, None] / 0.31) ** 2))
        g /= g.sum()
        self.ref = (ref * g).sum()
        sigma = ((ref - self.ref).square() * g).sum().sqrt().clamp_min(4.0)
        centered = g * (ref - self.ref) / sigma
        self.k = torch.stack([g, centered], 0).unsqueeze(1)
        self.pos = axis(-self.px, self.px + 1)
        self.prior = (self.pos[:, None] ** 2 + self.pos**2) / (2 * (0.3 * self.v) ** 2)
        self.y = axis(0, 48) - self.my
        self.x = axis(0, 64) - self.mx

    def patch(self, luma, margin):
        a = self.span + margin
        x, y = self.mx, self.my
        padded = F.pad(luma, (a, a, a, a), "replicate")
        return padded[:, :, y : y + 2 * a + 1, x : x + 2 * a + 1]

    def locate(self, rgb):
        return self.locate_luma(luminance(rgb))

    def locate_luma(self, level):
        patch = self.patch(level, self.px)
        # Gaussian-windowed normalized cross-correlation. Subtract the
        # local average so an exposure shift does not itself move the match.
        mean, cov = F.conv2d(patch, self.k).unbind(1)
        var = F.conv2d(patch.square(), self.k[:1]).squeeze(1) - mean.square()
        response = (cov * torch.rsqrt(var.clamp_min(16))).clamp(-1, 1)
        sim = F.softmax((32 * response - self.prior).flatten(1), dim=-1).reshape_as(
            mean
        )
        dx = (sim * self.pos).sum((1, 2))
        dy = (sim * self.pos[:, None]).sum((1, 2))
        target = (sim * mean).sum((1, 2))
        level = (sim * response).sum((1, 2))
        return dx, dy, target, level

    def residual(self, dx, dy, level, difference):
        # The radial falloff has value and derivative zero at the edge.
        right = (self.x - dx[:, None]) / (1.14 * self.v)
        down = (self.y - dy[:, None]) / (1.32 * self.v)
        w = (
            (1.0 - (right.square()[:, None, :] + down.square()[:, :, None]))
            .clamp_min(0)
            .square()
        )
        strength = ((level - 0.37) / 0.32).clamp(0, 1)
        delta = (difference * 0.8).clamp(-8, 8) * strength
        return delta[:, None, None] * w

    def correction(self, rgb):
        dx, dy, target, level = self.locate(rgb)
        return self.residual(dx, dy, level, self.ref - target)

    def corrected(self, rgb):
        if rgb.shape[1:] != self.grid_size:
            raise ValueError("Calibrate again after changing resolution")
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            gain = self.correction(rgb)
            offset = F.interpolate(
                gain[:, None], size=rgb.shape[1:3], mode="bilinear", align_corners=False
            )
            return rgb + offset.permute(0, 2, 3, 1)

    def __call__(self, rgb):
        return self.corrected(rgb).round_().clamp_(0, 255).byte()
