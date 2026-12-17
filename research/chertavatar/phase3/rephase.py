"""Temporal sink rephasing for the cached *video self-attention* reads.

See RePhase Forcing (arXiv:2612.15158), especially equations 3–6.
Here the anchor is only four video latents long, with relative positions
and a 12-latent window. Use the real split layout. LTX orders frequency
triplets globally before splitting them into heads. An individual band
can affect only one head. All measurements below average over all heads.
"""

import math
from dataclasses import dataclass

import torch

FRAME = 192
BLOCK = 4 * FRAME
SECONDS = 32 / 25
OFFSET = 16 / 25


@dataclass(frozen=True)
class Bands:
    heads: int
    width: int
    frequencies: torch.Tensor
    index: torch.Tensor

    @classmethod
    def layout(cls, model, device):
        from ltx_core.model.transformer import rope

        prep = model.video_args_preprocessor.simple_preprocessor
        dim = prep.inner_dim
        heads = prep.num_attention_heads
        if prep.rope_type != rope.LTXRopeType.SPLIT or dim % (heads * 2):
            raise ValueError("Expected the pinned LTX split rotation")
        grid = (
            rope.generate_freq_grid_np
            if prep.double_precision_rope
            else rope.generate_freq_grid_pytorch
        )
        rates = (
            2
            * grid(prep.positional_embedding_theta, 3, dim).double().cpu()
            / prep.max_pos[0]
        )
        half = math.pi / rates
        chosen = torch.where((half >= SECONDS) & (half <= 3 * SECONDS))[0]
        if not 0 < chosen.numel() <= 200 or rates.numel() != dim // 6:
            raise ValueError("Unexpected temporal spectrum")
        return cls(
            heads,
            dim // (2 * heads),
            rates[chosen].float().to(device),
            chosen.to(device),
        )

    def columns(self):
        size = self.width * self.heads
        column = (size % 3) + 3 * self.index
        return column // self.width, column % self.width


def change(query, key, bands):
    """Sink attention per frame, and the response to shifting ONE band.

    query and key are already rotated. Evaluate a change in score without
    duplicating all the keys per frequency. Normalize with ALL non-sink
    keys included. Calling this function never affects a denoising result.
    """
    h, c = bands.columns()
    heads, width = bands.heads, bands.width
    if key.shape != (1, 3 * BLOCK, heads * width * 2) or query.shape[0] != 1:
        raise ValueError("Unexpected attention lattice")

    def split(a):
        return a.view(a.shape[1], heads, 2 * width).transpose(0, 1).float()

    q, k = split(query), split(key)
    scale = (2 * width) ** -0.5
    logits = torch.bmm(q, k.transpose(1, 2)) * scale
    original = logits.softmax(-1)[..., :BLOCK].unflatten(-1, (4, FRAME)).sum(-1)
    offset = bands.frequencies * OFFSET
    x0, x1 = q[h, :, c], q[h, :, c + width]
    y0, y1 = k[h, :BLOCK, c], k[h, :BLOCK, c + width]
    even = x0.unsqueeze(-1) * y0.unsqueeze(-2) + x1.unsqueeze(-1) * y1.unsqueeze(-2)
    odd = x1.unsqueeze(-1) * y0.unsqueeze(-2) - x0.unsqueeze(-1) * y1.unsqueeze(-2)
    even.mul_(((offset.cos() - 1) * scale)[:, None, None])
    odd.mul_((offset.sin() * scale)[:, None, None])
    other = logits[..., BLOCK:].logsumexp(-1)[h, :, None]
    residuals = []
    for direction in (1, -1):
        moved = logits[h, :, :BLOCK] + even + direction * odd
        shifted = torch.cat((moved, other), -1).softmax(-1)[..., :BLOCK]
        delta = shifted.unflatten(-1, (4, FRAME)).sum(-1) - original[h]
        residuals.append(delta.mean(1) / heads)
    return original.mean((0, 1)), torch.stack(residuals)


def choose(response):
    """Retain positive bands that respond consistently in both portraits.

    Shape is [portrait, band, 4]. Return a mask, never a fabricated band.
    """
    if (
        response.ndim != 3
        or response.shape[0] != 2
        or response.shape[-1] != 4
        or not response.isfinite().all()
    ):
        raise ValueError("Expected a paired transfer probe")
    weighted = (response * response.new_tensor([0, 1, 2, 3])).sum(-1) / 6
    scores = weighted.mean(0)
    return (weighted > 0).all(0) & (scores >= 0.20 * scores.max())


class AnchorShift:
    """Shift selected key rotations only when reading the frozen video anchor.

    The first block is the fixed historical reference. Its features, current
    queries, recent history and all other rotary columns stay unmodified.
    A graph captures these buffers once. Only the scalar changes on replay.
    """

    def __init__(self, bands, selected):
        lookup = bands.index.tolist()
        if (
            not selected
            or len(set(selected)) != len(selected)
            or not set(selected) <= set(lookup)
        ):
            raise ValueError("Invalid set of anchor bands")
        h, c = bands.columns()
        keep = torch.tensor([i in selected for i in lookup], device=h.device)
        self.shape = (1, bands.heads, 2 * BLOCK, bands.width)
        self.phase = bands.frequencies.new_zeros((1, bands.heads, 1, bands.width))
        self.phase[0, h[keep], 0, c[keep]] = bands.frequencies[keep] * OFFSET
        self.direction = self.phase.new_zeros(())

    @classmethod
    def from_probe(cls, model, device, info):
        bands = Bands.layout(model, device)
        if (
            model.video_args_preprocessor.audio_cross_attention_dim
            == 2 * bands.width * bands.heads
            or info["heads"] != bands.heads
            or info["width"] != bands.width
            or info["delta"] != OFFSET
            or info["index"] != bands.index.tolist()
            or info["rate"] != bands.frequencies.tolist()
        ):
            raise ValueError("Incompatible video frequency layout")
        return cls(bands, info["selected"])

    def select(self, direction):
        if direction not in (0, 1, -1):
            raise ValueError("Require a zero or one half-block intervention")
        self.direction.fill_(direction)

    def apply(self, positions):
        a, b = positions
        expected = (1, self.shape[1], self.shape[3])
        if (
            a.shape != b.shape
            or a.ndim != 4
            or a.shape[:2] + a.shape[3:] != expected
            or a.size(2) not in (BLOCK * 3, BLOCK * 2 + BLOCK // 2)
        ):
            raise ValueError("Unexpected video cache rotation")
        delta = self.phase * self.direction
        s, c = delta.sin(), delta.cos()
        aa, bb = a[:, :, :BLOCK].float(), b[:, :, :BLOCK].float()
        return tuple(
            torch.cat((part.to(old.dtype), old[:, :, BLOCK:]), 2)
            for part, old in ((aa * c - bb * s, a), (bb * c + aa * s, b))
        )
