"""Optional appearance anchoring in the decoder, independent of motion history.

Use per-channel statistics of a real preceding block, never an RGB frame
or a reference mask. The target is constant until the session resets.
"""

from dataclasses import dataclass

import torch

# (mean blend, contrast blend). Gains are limited to one reference unit.
GAINS = {
    "center": (0.5, 0.0),
    "strong": (0.9, 0.0),
    "balance": (0.75, 0.5),
    "still": (0.75, 0.5),
}


def neighborhood(x):
    from torch.nn.functional import avg_pool2d

    b, c, t, h, w = x.shape
    return avg_pool2d(
        x.reshape(b, c * t, h, w), 3, 1, 1, count_include_pad=False
    ).reshape_as(x)


@dataclass(frozen=True)
class Stationary:
    """Optional high-frequency reference in decoder coordinates.

    Only affect locations stable at warm-up and still very close to that
    appearance. No face box or optical flow enters the model. The gate
    vanishes on large discrepancies, including when the foreground moves.
    """

    reference: torch.Tensor
    variance: torch.Tensor

    @classmethod
    def observe(cls, frames):
        var, mu = torch.var_mean(frames.float(), dim=2, correction=0, keepdim=True)
        return cls(mu.to(frames.dtype), var.mean(1, keepdim=True))

    def apply(self, features):
        if self.reference.shape != features[:, :, :1].shape:
            raise ValueError("Incompatible reference extent")
        delta = self.reference - features
        disagreement = delta.square().mean(1, keepdim=True, dtype=torch.float32)
        # PixelNorm gives unit RMS. At 0.1 mean squared feature error
        # (about 0.95 cosine for unit RMS), revert to the moving prediction.
        weight = (1 - 10 * neighborhood(disagreement + self.variance)).clamp_(0, 1)
        local = delta - neighborhood(delta)
        return features.addcmul(local, weight.square().to(features.dtype), value=0.6)


@dataclass(frozen=True)
class Anchor:
    location: torch.Tensor
    scale: torch.Tensor
    spatial: Stationary | None = None

    @classmethod
    def from_start(cls, x, *, spatial=False):
        if x.ndim != 5 or x.size(0) != 1 or x.size(2) < 8:
            raise ValueError("Need an initial decoder trajectory")
        variance, mean = torch.var_mean(
            x[:, :, -8:].float(), dim=(2, 3, 4), correction=0, keepdim=True
        )
        return cls(
            mean,
            variance.clamp_min(1e-6).sqrt(),
            Stationary.observe(x[:, :, -8:]) if spatial else None,
        )

    def correct(self, x, name):
        if x.ndim != 5 or x.shape[:2] != self.location.shape[:2]:
            raise ValueError("Appearance anchor does not match the decoder")
        bias, scale = GAINS[name]
        # Bound shifts and contrast changes. Spatial offsets are uniform,
        # so no reference edges, pose, eyes or individual pixels are copied.
        if scale:
            variance, center = torch.var_mean(
                x, dim=(-2, -1), correction=0, keepdim=True
            )
            center = center.float()
            ratio = self.scale / variance.float().clamp_min(1e-6).sqrt()
            slope = 1.0 + scale * (ratio - 1.0).clamp(-0.1, 0.1)
        else:
            center = x.mean(dim=(-2, -1), dtype=torch.float32, keepdim=True)
        limit = self.scale * 0.15
        shift = bias * (self.location - center).clamp(-limit, limit)
        if scale:
            adjusted = x.mul(slope.to(x.dtype)).add_(
                (shift + center * (1.0 - slope)).to(x.dtype)
            )
            if name == "still":
                if self.spatial is None:
                    raise ValueError("No spatial reference for this call")
                return self.spatial.apply(adjusted)
            return adjusted
        return x + shift.to(x.dtype)

    def hook(self, name):
        if name not in GAINS:
            raise ValueError(name)

        def apply(module, inputs, out):
            return self.correct(out, name)

        return apply


class Calibrate:
    """Observe a single generated warm-up. Use one instance per portrait."""

    def __init__(self, *, spatial=False):
        self.anchor = None
        self.spatial = spatial

    def observe(self, module, inputs, out):
        if self.anchor is None:
            self.anchor = Anchor.from_start(out, spatial=self.spatial)
