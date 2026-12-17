"""Bounded cross-frame attention emphasis, inspired by Enhance-A-Video.

This LTX trunk has joint spatiotemporal attention. Use a 4 x 4 grid of
same-position temporal probes, never the full spatial attention matrix.
The denoised queries come last in native order, including after a rewind.
"""

import torch

ARMS = {
    "middle": (16, 32, 0.06),
    "late": (32, 48, 0.06),
    "wide": (8, 40, 0.03),
    "neutral": (0, 0, 0.0),
}


def intensity(q, k, heads):
    def temporal(x):
        if x.shape[1] % 192 or x.shape[0] != 1:
            raise ValueError("Expected a 12 x 16 temporal token lattice")
        s = x.view(1, -1, 12, 16, heads, x.shape[-1] // heads)[:, :, 1::3, 2::4]
        return s.permute(0, 2, 3, 4, 1, 5).reshape(-1, s.shape[1], s.shape[-1])

    query = temporal(q)
    key = temporal(k)
    total = key.size(1)
    first = total - query.size(1)
    if first < 0 or total <= 1:
        raise ValueError("Empty temporal range")
    score = (
        torch.bmm(query, key.transpose(1, 2)).float() * query.shape[-1] ** -0.5
    ).softmax(-1)
    self_mass = torch.diagonal(score, offset=first, dim1=-2, dim2=-1).mean()
    return (1 - self_mass) / (total - 1)


class TemporalGain:
    def __init__(self, b):
        self.budget = torch.zeros(48, device=b.device, dtype=torch.float)
        self.readings = torch.zeros_like(self.budget)
        self.select("neutral")

    def select(self, name):
        a, b, limit = ARMS[name]
        self.budget.zero_()
        self.budget[a:b].fill_(limit)

    def __call__(self, key, q, k, v, heads, value):
        step, index = key
        layer, path = divmod(index, 4)
        # Leave the first pass, history and audio/cross-modal outputs intact.
        if step != 1 or path or layer < 8:
            return value
        cfi = intensity(q, k, heads)
        self.readings[layer].copy_(cfi)
        total = k.size(1) // 192
        # Only substantial mean off-diagonal mass lifts the layer.
        # Temperature 1.25 x length, bounded to the ablation's budget.
        extra = torch.minimum((1.25 * total * cfi - 1).clamp_min(0), self.budget[layer])
        return value * (1 + extra).to(value.dtype)
