"""Compare two attention memories with identical projection and noise schedules.

All comparisons use a shared 12 x 16 spatial lattice. The two-step trunk
keeps its original attention. Only the *output* of a video self-attention
layer at high noise can change. Keys, values and historical query rows
are read-only. The auxiliary memory comes from a quiet, disposable front
pass at the beginning of the session, independent of any scored speech.
"""

import math

import torch
from torch.nn.functional import scaled_dot_product_attention

LAYERS = (4, 8, 12, 16, 20, 23)
SPAN = 768
GAIN = 0.06
METHODS = ("joint", "fixedLow", "liveLow", "fixedAll")


def basis(height=12, width=16, side=4):
    """Sixteen orthonormal spatial modes including the DC coefficient."""

    def axis(n):
        if not 0 < side <= n:
            raise ValueError("Invalid frequency width")
        i = torch.arange(n, dtype=torch.float64)
        table = torch.cos(math.pi / n * (i[:, None] + 0.5) * i[:side])
        table[:, 0] *= math.sqrt(0.5)
        return math.sqrt(2 / n) * table

    return torch.kron(axis(height), axis(width))


def project(delta, modes):
    if delta.ndim != 3 or delta.size(1) % modes.size(0):
        raise ValueError("Need complete spatial maps")
    x = delta.reshape(-1, modes.size(0), delta.size(2))
    return (modes @ (modes.T @ x)).reshape_as(delta)


def active(key):
    step, index = key
    layer, path = divmod(index, 4)
    return step == 0 and path == 0 and layer in LAYERS


class QuietBank:
    """Collect K/V once, before the first question arrives."""

    def __init__(self):
        self.rows = {}

    def __call__(self, key, q, k, v, heads, value):
        if active(key):
            if key in self.rows or k.shape != v.shape or k.shape[1] != 3 * SPAN:
                raise ValueError("Expected one silent front pass")
            self.rows[key] = tuple(z[:, :SPAN].clone() for z in (k, v))
        return value


class FixedAnchor:
    # This post-attention module is safe for the selective projection cache.
    preserves_projections = True

    def __init__(self, device):
        self.modes = basis().to(dtype=torch.bfloat16, device=device)
        self.fixed = torch.zeros((), dtype=torch.bool, device=device)
        self.gains = torch.zeros(2, dtype=torch.float32, device=device)
        self.pairs = {}

    def stage(self, bank):
        if sorted(bank.rows) != [(0, i * 4) for i in LAYERS]:
            raise ValueError("Missing silent history")
        for key, pair in bank.rows.items():
            if key not in self.pairs:
                self.pairs[key] = tuple(torch.empty_like(z) for z in pair)
            for dest, src in zip(self.pairs[key], pair, strict=True):
                if src.shape != dest.shape or src.dtype != self.modes.dtype:
                    raise ValueError("Different feature width or precision")
                dest.copy_(src)
        self.select("joint")

    @property
    def size(self):
        return sum(z.nbytes for pair in self.pairs.values() for z in pair)

    def select(self, method):
        if method not in METHODS:
            raise ValueError("Unknown memory intervention")
        self.fixed.fill_(method != "liveLow")
        self.gains[0].fill_(GAIN if method in ("liveLow", "fixedLow") else 0)
        self.gains[1].fill_(GAIN if method == "fixedAll" else 0)

    def __call__(self, key, q, k, v, heads, value):
        if not active(key):
            return value
        width = min(SPAN, q.size(1))
        if (
            k.shape != v.shape
            or k.size(1) != SPAN * 3
            or width not in (SPAN, SPAN // 2)
            or value.shape != q.shape
            or value.dtype != self.modes.dtype
        ):
            raise ValueError("Unexpected attention extent")

        def arrange(t):
            return t.reshape(1, t.size(1), heads, -1).transpose(1, 2)

        nk, nv = self.pairs[key]
        anchor = (
            scaled_dot_product_attention(
                arrange(q[:, -width:]),
                arrange(torch.where(self.fixed, nk, k[:, :SPAN])),
                arrange(torch.where(self.fixed, nv, v[:, :SPAN])),
            )
            .transpose(1, 2)
            .reshape(1, width, -1)
        )
        live = value[:, -width:]
        delta = anchor - live
        smooth = project(delta, self.modes)
        new = (
            live.float()
            + self.gains[0] * smooth.float()
            + self.gains[1] * delta.float()
        )
        out = value.clone()
        out[:, -width:].copy_(new)
        return out
