"""Portrait-conditioned luma readout from frozen video decoder features.

A single image VAE roundtrip supplies per-session regression targets.
No denoising, history, spatial templates or previous output pixels are
needed to apply the readout. All filters are spatial and time independent.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

METHODS = ("stock", "sharp", "bands", "feature", "shrink")
LIMIT = 5.0
# Preserve contrast for the full and damped readouts, respectively.
PRESERVE = {"contour": "feature", "faint": "shrink"}


def y(x):
    if x.ndim != 5 or x.shape[0:2] != (1, 3):
        raise ValueError("One video at a time")
    z = x[0].float()
    return (z[0] * 0.299 + z[1] * 0.587 + z[2] * 0.114) * 127.5


def high(x, k=3):
    return x - F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)


def preserve(image, change):
    """Keep mean edge strength close to the unadjusted picture.

    One Newton step on mean absolute high-pass response, with respect to
    the amount of existing detail to restore. No cross-frame pooling and
    no amplification when the directional derivative is too small.
    """
    if image.shape != change.shape or image.ndim != 3:
        raise ValueError("Expected one change map per tick")
    plane = (-1, -2)
    detail = high(image)
    pred = detail + high(change)
    lost = (detail.abs() - pred.abs()).mean(plane, keepdim=True)
    slope = (pred.sign() * high(detail)).mean(plane, keepdim=True)
    gain = (lost / slope.clamp_min(1e-3)).clamp(0.0, 0.20)
    return change + torch.where(slope > 1e-3, gain, 0.0) * detail


def bands(image):
    fine = high(image)
    return torch.stack(
        (fine, high(image, 5) - fine, high(image, 9) - high(image, 5)), -1
    )


def hidden(x):
    if x.ndim != 5 or x.shape[0] != 1 or x.shape[1] != 128:
        raise ValueError("Expected normalized patch features from LTX")
    # High-pass the 1/4 grid. Remove spatially constant components so the
    # fit cannot learn a separate DC offset for each pixel-shuffle phase.
    features = F.silu(x[0].permute(1, 0, 2, 3).float())
    return high(features).permute(0, 2, 3, 1)


def solve(a, b, ridge):
    # Every sample in a row. Regularize relative to the observed energy.
    if a.ndim != 2 or b.ndim != 2 or len(a) != len(b) or ridge <= 0:
        raise ValueError("Expected paired samples")
    gram = a.T @ a
    scale = gram.diagonal()
    result = torch.linalg.solve(
        gram + torch.diag((scale + 0.01 * scale.mean()).clamp_min(1e-4) * ridge),
        a.T @ b,
    )
    if not torch.isfinite(result).all():
        raise ValueError("Invalid residual calibration")
    return result.contiguous()


@dataclass(frozen=True)
class Readout:
    response: torch.Tensor
    scales: torch.Tensor

    @classmethod
    def fit(cls, px, recovered, features):
        if px.shape != recovered.shape or px.shape[2] != 1 or features.shape[2] != 1:
            raise ValueError("Calibrate with just one matching portrait")
        return cls._estimate(px, recovered, features)

    @classmethod
    def from_view(cls, portrait, transform, extract):
        """Calibrate only from the first image. Never observe the caller's next view."""
        if portrait.ndim != 5 or portrait.shape[:3] != (1, 3, 1):
            raise ValueError("Use one initial picture")
        batch = transform(portrait)
        if batch.shape != (1, 3, 9, *portrait.shape[-2:]):
            raise ValueError("Expected nine synthetic shifts of this picture")
        decoded, h = extract(batch)
        if decoded.shape != batch.shape or h.shape[2] != 9:
            raise ValueError("Missing subpixel features")
        return cls._estimate(batch, decoded, h)

    @classmethod
    def _estimate(cls, px, recovered, features):
        with torch.autocast(px.device.type, enabled=False):
            ref, base = y(px), y(recovered)
            error = high(ref - base, 5)
            design = hidden(features)
            target = F.pixel_unshuffle(error[:, None], 4).permute(0, 2, 3, 1)
            if target.shape[:3] != design.shape[:3]:
                raise ValueError("Wrong patch dimensions")
            # Remove two cells around the padded border during calibration.
            d = design[:, 2:-2, 2:-2].reshape(-1, 128)
            t = target[:, 2:-2, 2:-2].reshape(-1, 16)
            w = solve(d, t, 0.25)
            filters = bands(base)[:, 8:-8, 8:-8]
            a = solve(filters.reshape(-1, 3), error[:, 8:-8, 8:-8].reshape(-1, 1), 0.1)
            return cls(w, a.clamp(-0.5, 0.5))

    def residual(self, name, image, features):
        if name == "stock":
            return torch.zeros_like(image)
        if name == "sharp":
            return 0.10 * high(image)
        if name == "bands":
            return (bands(image) @ self.scales).squeeze(-1)
        if name in PRESERVE:
            raw = self.residual(PRESERVE[name], image, features)
            return preserve(image, raw)
        if (
            name not in ("feature", "shrink")
            or features is None
            or features.shape[2] != len(image)
        ):
            raise ValueError("Unaligned VAE features or unknown intervention")
        fine = F.pixel_shuffle(
            (hidden(features) @ self.response).permute(0, 3, 1, 2), 4
        ).squeeze(1)
        if fine.shape != image.shape:
            raise ValueError("Unmatched detail residual")
        # Project the readout back into a high band and suppress grain in
        # blocks where the current output has little contrast.
        fine = high(fine, 5)
        if name == "shrink":
            v = F.avg_pool2d(high(image).abs(), 5, 1, 2, count_include_pad=False)
            fine *= 0.5 * v / (v + 2)
        return fine

    def apply(self, name, rgb, features=None):
        if name == "stock":
            return rgb
        with torch.autocast(rgb.device.type, enabled=False):
            delta = self.residual(name, y(rgb), features).clamp(-LIMIT, LIMIT)
            return rgb.float() + delta[None, None] / 127.5


def readout_hooks(calibration, name, normalize):
    """Local to one invocation. Associate each output pixel with its own tick.

    Support trimming leaves one tick before every interval and, on
    intermediate intervals, one tick after it for the symmetric last conv.
    The value after the normalizer is *not* used to advance stream state.
    """
    if name not in {"fp32", "shrink", *PRESERVE}:
        raise ValueError("Unknown generation correction")
    pending = []

    def capture(module, args, h):
        if pending:
            raise ValueError("One decoder invocation at a time")
        corrected = normalize(module, args, h)
        pending.append(corrected)
        return corrected

    def apply(module, args, rgb):
        if len(pending) != 1:
            raise ValueError("Missing matched features")
        h = pending.pop()
        count = rgb.shape[2]
        if count not in (16, 32) or h.size(2) - count not in (1, 2):
            raise ValueError("Expected a 16- or 32-tick steady-state render")
        if name == "fp32":
            return rgb.float()
        return calibration.apply(name, rgb, h[:, :, 1 : 1 + count])

    return capture, apply
