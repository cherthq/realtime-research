"""Auxiliary latent correction. No teacher target or future block is an input."""

import torch
from torch import nn

FAMILY = ("current", "past", "coarse", "temporal", "spatial")


class Repair(nn.Module):
    def __init__(self, variant, width=192):
        super().__init__()
        count = min(3, 1 + FAMILY.index(variant))
        self.variant = variant
        self.count = count
        self.embed = nn.Linear(128 * count + 8, width)
        self.act = nn.SiLU()
        self.mix = nn.Linear(width, width)
        self.out = nn.Linear(width, 128, bias=False)
        nn.init.zeros_(self.out.weight)
        self.time = variant in ("temporal", "spatial")
        if self.time:
            self.cells = nn.Linear(4, 4, bias=False)
            nn.init.zeros_(self.cells.weight)
        if variant == "spatial":
            self.local = nn.Conv3d(
                width, width, (1, 3, 3), padding=(0, 1, 1), groups=width, bias=False
            )
            nn.init.zeros_(self.local.weight)
        self.register_buffer(
            "pos", torch.eye(4).reshape(1, 4, 1, 1, 4), persistent=False
        )

    def forward(self, shown, past, coarse, weights):
        # Mix only within the already finished block before the next prediction.
        b, c, t, h, w = shown.shape
        assert (c, t, h, w) == (128, 4, 12, 16) and weights.shape == (b, 4)
        x = shown.float()
        features = [x]
        if self.count >= 2:
            features.append((x - past.float()) * 2)
        if self.count >= 3:
            features.append((x - coarse.float()) * 4)
        parts = [v.movedim(1, -1) for v in features]
        parts.extend(
            [
                self.pos.expand(b, t, h, w, 4),
                weights[:, None, None, None].expand(b, t, h, w, 4),
            ]
        )
        y = self.act(self.embed(torch.cat(parts, -1)))
        if self.time:
            y = y + self.cells(y.movedim(1, -1)).movedim(-1, 1)
        if self.variant == "spatial":
            y = y + self.local(y.movedim(-1, 1)).movedim(1, -1)
        return (self.out(self.act(self.mix(y))) * 0.1).movedim(-1, 1)


def apply(shown, delta, keep, gain=1.0):
    """Protect selected cells in generator history without touching shown."""
    return (shown.float() + gain * (1.0 - keep) * delta).to(shown.dtype)
