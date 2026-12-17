"""A local, pose-aware listener readout on the final normalized VAE layer.

This is a diagnostic. The same causal context and predicted motion feed
the next generator block in all arms. Do not modify a committed tensor.
"""

from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

from .quiet_history import REGISTERED, WARM


def edges(x):
    smooth = F.avg_pool2d(x, 5, 1, padding=2, count_include_pad=False)
    return F.normalize(x - smooth, dim=1, eps=1e-4)


def coords(h, w, device):
    y, x = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return torch.stack((x, y), -1)


class LandmarkTemplate:
    """Match the cheeks and nose, excluding the moving central lip tokens.

    A 4x4 pixel patch corresponds to one terminal decoder token. Search in
    feature space rather than tracking RGB or running landmarks per frame.
    Extrapolating a weak or offscreen match disables the residual.
    """

    def __init__(self, center, reference):
        w = self.width = center[2] / 4
        cx, cy = [(c + 0.5) / 4 - 0.5 for c in center[:2]]
        self.x, self.y = round(cx), round(cy)
        self.rx, self.ry = max(4, round(0.92 * w)), max(3, round(0.73 * w))
        self.radius = r = max(4, round(0.58 * w))
        self.top, self.left = self.y - self.ry - r, self.x - self.rx - r
        self.bottom, self.right = self.y + self.ry + r + 1, self.x + self.rx + r + 1
        self.visible = (
            0 <= self.top < self.bottom <= 96 and 0 <= self.left < self.right <= 128
        )
        if not self.visible:
            return
        if (
            reference.ndim != 4
            or reference.shape[0] != 1
            or reference.shape[2:] != (96, 128)
            or not reference.is_floating_point()
        ):
            raise ValueError("Need a single, committed quiet activation")
        ref = self.part(reference).contiguous().float().clone()
        device = ref.device
        self.xy = coords(*ref.shape[-2:], device)
        origin = self.xy.new_tensor([cx - self.left, cy - self.top])
        self.d = (self.xy - origin) / w
        self.norm = self.xy.new_tensor([ref.size(-1), ref.size(-2)])
        dist = (self.d / self.d.new_tensor([0.59, 0.245])).square().sum(-1)
        ring = ((dist - 1) * 2).clamp(0, 1)[r:-r, r:-r]
        self.correlation = (edges(ref)[:, :, r:-r, r:-r] * ring) / ring.sum().clamp_min(
            1
        )
        self.options = coords(2 * r + 1, 2 * r + 1, device).view(1, -1, 2) - r
        self.ref = ref

    def part(self, x):
        return x[:, :, self.top : self.bottom, self.left : self.right]

    def locate(self, sample):
        n = sample.size(0)
        similarity = F.conv2d(edges(sample), self.correlation).reshape(n, -1)
        peak, index = similarity.max(1, keepdim=True)
        index = index.unsqueeze(-1).expand(n, 1, 2)
        coarse = self.options.expand(n, -1, -1).gather(1, index)
        # Local soft estimate avoids integer jumps and cannot blend two
        # distant, ambiguous positions on the face.
        near = (self.options - coarse).abs().amax(dim=2) <= 1
        probs = (similarity * 26).masked_fill(~near, -torch.inf).softmax(1)
        shift = (self.options * probs.unsqueeze(-1)).sum(1)
        confidence = ((peak - 0.05) / 0.24).clamp(0, 1)
        margin = (self.radius - shift.abs().amax(dim=1, keepdim=True)).clamp(0, 1)
        return shift, confidence * margin

    def apply(self, x, variant):
        if variant not in REGISTERED or not self.visible:
            return x
        # Include only the direct temporal support of the requested half.
        # A speculative 32-tick decode must not inform the committed context.
        stop = min(x.size(2), 18)
        active = x[0, :, :stop].transpose(0, 1)
        with torch.autocast(x.device.type, enabled=False):
            sample = self.part(active).float()
            shift, confidence = self.locate(sample)
            if variant == "fixed":
                shift = torch.zeros_like(shift)
            shift = shift[:, None, None, :]
            grid = 2 * (self.xy - shift + 0.5) / self.norm - 1
            target = F.grid_sample(
                self.ref.expand(len(sample), -1, -1, -1),
                grid,
                align_corners=False,
                padding_mode="border",
            )
            displacement = self.d - shift / self.width
            radius = (
                (displacement / displacement.new_tensor([0.74, 0.39]))
                .square()
                .sum(-1)
                .sqrt()
            )
            mask = (
                1 + torch.cos(torch.pi * ((radius - 0.43) / 0.57).clamp(0, 1))
            ) * 0.5
            diff = target - sample
            weight = confidence.view(-1, 1, 1, 1) * mask[:, None]
            if variant == "trigger":
                # Suppress small departures, e.g. motion of an already closed mouth.
                err = (diff.square().mean(1) * mask).sum((1, 2)) / mask.sum(
                    (1, 2)
                ).clamp_min(1)
                weight *= ((err - 0.020) / 0.070).clamp(0, 1).view(-1, 1, 1, 1)
            strength = 0.50 if variant == "gentle" else 0.84
            result = x.clone()
            self.part(result[0, :, :stop].transpose(0, 1)).copy_(
                sample + strength * weight * diff
            )
            return result


@dataclass(frozen=True)
class Listener:
    arm: str
    count: int = 0
    template: object = None
    pending: object = None

    def advance(self, x, silent, clear):
        if (
            self.arm not in REGISTERED
            or self.pending is not None
            or (clear and not silent)
        ):
            raise ValueError("Invalid quiet state")
        if (
            x.ndim != 5
            or x.size(0) != 1
            or x.shape[3:] != (96, 128)
            or x.size(2) not in (17, 18, 33)
            or not x.is_floating_point()
        ):
            raise ValueError("Expected 512 output geometry with a temporal halo")
        if not clear:
            return Listener(self.arm), x, False
        if self.count < WARM:
            # Index 0 is the left neighbor, 16 the last committed feature.
            final = x[:, :, 16].clone() if self.count + 1 == WARM else None
            return replace(self, count=self.count + 1, pending=final), x, False
        if self.template is None or not self.template.visible:
            return self, x, False
        return self, self.template.apply(x, self.arm), True

    def commit(self, rgb, locate):
        if self.pending is None:
            return self
        point = locate(rgb)
        template = None if point is None else LandmarkTemplate(point, self.pending)
        return replace(self, template=template, pending=None)
