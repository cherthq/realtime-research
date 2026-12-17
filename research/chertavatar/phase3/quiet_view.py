"""Private ablation of a display-only readout on the final VAE features.

Only committed decoder output contributes to the statistics. The state is
returned to the caller and never written onto the renderer or its history.
"""

from dataclasses import dataclass

import torch

from .quiet_history import VIEWS, WARM


def region(x, point, above=False):
    px, py, width = point
    h, w = x.shape[-2:]
    if not (0 <= px < 512 and 0 <= py < 384 and 4 <= width < 256 and h * 4 == w * 3):
        raise ValueError("Expected the original 4:3 portrait and its mouth box")
    py -= width if above else 0
    scale = w / 512
    rx, ry = width * scale * 0.84, width * scale * 0.46
    cx, cy = px * scale - 0.5, py * scale - 0.5
    i, j = int(cy - ry), int(cx - rx)
    k, l = int(cy + ry) + 2, int(cx + rx) + 2
    if not (0 <= i < k <= h and 0 <= j < l <= w):
        raise ValueError("Off-screen intervention")
    y = torch.arange(i, k, device=x.device, dtype=torch.float)
    z = torch.arange(j, l, device=x.device, dtype=torch.float)
    d = ((y[:, None] - cy) / ry).square() + ((z[None, :] - cx) / rx).square()
    mask = torch.cos(d.sqrt().clamp_max(1) * torch.pi).add_(1).mul_(0.5)
    return (slice(i, k), slice(j, l)), mask


@dataclass(frozen=True)
class QuietView:
    point: tuple
    arm: str
    count: int = 0
    speech: tuple = ()
    mean: object = None
    stencil: object = None

    def advance(self, x, silent, clear):
        """silent describes the current 16 ticks, clear includes the 7-tick preview."""
        if (
            self.arm not in VIEWS
            or (clear and not silent)
            or x.ndim != 5
            or x.size(0) != 1
            or x.size(2) not in (17, 18, 33)
            or not x.is_floating_point()
        ):
            raise ValueError("Incompatible audio or final decoder features")
        stencil = self.stencil or region(x, self.point, self.arm == "above")
        (h, w), mask = stencil
        part = x[:, :, :, h, w]
        # Never record either neighboring tick. No arithmetic on the saved
        # context, even when a previously rendered suffix is replaced.
        if not silent:
            active = (*self.speech, part[:, :, 1:17].mean(2, True, dtype=torch.float))[
                -WARM:
            ]
            return QuietView(self.point, self.arm, 0, active, None, stencil), x, False
        if not clear:
            return (
                QuietView(self.point, self.arm, 0, self.speech, None, stencil),
                x,
                False,
            )
        if self.count < WARM:
            item = part[:, :, 1:17].mean(2, True, dtype=torch.float)
            nxt = item if not self.count else self.mean.lerp(item, 1 / (self.count + 1))
            return (
                QuietView(
                    self.point, self.arm, self.count + 1, self.speech, nxt, stencil
                ),
                x,
                False,
            )
        if not self.speech:
            return self, x, False
        if self.arm == "settle":
            diff = (part.float() - self.mean).clamp(-0.55, 0.55) * 0.55
        else:
            axis = (torch.stack(self.speech).mean(0) - self.mean).clamp(-0.55, 0.55)
            # Remove only the positive component of the local change in the
            # speech direction. One coefficient per tick, never across ticks.
            weighted = axis * mask
            length = (axis * weighted).sum().clamp_min(1.0e-6)
            gain = (
                ((part.float() - self.mean) * weighted).sum((1, 3, 4), keepdim=True)
                / length
            ).clamp_(0, 1.5)
            diff = gain * axis
        y = x.clone()
        y[:, :, :, h, w] = (part.float() - diff * mask).to(x.dtype)
        return self, y, True
