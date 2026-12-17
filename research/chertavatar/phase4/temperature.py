"""Estimate temporal concentration once while the portrait is quiet.

This is a per-head warm-up variant of Spectral Transport Homeostasis
(https://arxiv.org/abs/2609.08505). AvatarForever has joint video attention.
Use a sparse same-position proxy and never build the full score matrix in
the streaming path.
"""

import math
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from .studies import ARMS

METHODS = ARMS["energy"]
LAYERS = 48
SITES = 192


def entropy(p):
    return -(p * p.clip(min=1e-25).log()).sum(-1) / math.log(p.size(-1))


def tension(a):
    """One row-normalized, square temporal matrix per site and head."""
    if a.ndim < 2 or a.size(-1) != a.size(-2) or a.size(-1) < 2:
        raise ValueError("Expect at least two query and key frames")
    gram = a @ a.transpose(-1, -2)
    eig = torch.linalg.eigvalsh(gram).clamp_min(0)
    return entropy(a).mean(-1) - entropy(eig / eig.sum(-1, keepdim=True))


def temperatures(score, method):
    if score.ndim != 2 or score.size(0) != LAYERS or method not in METHODS:
        raise ValueError("Need per-head observations on the loaded model")
    depth = torch.linspace(0, math.pi, LAYERS, device=score.device)
    multiplier = 0.05 * (1 - depth.cos())[:, None]
    if method == "joint":
        return torch.ones_like(score)
    if method == "flat":
        score = score.mean(-1, keepdim=True).expand_as(score)
    return torch.exp(multiplier * score * (-1 if method == "reverse" else 1))


def temporal(q, k, heads):
    if (
        k.shape != q.shape
        or q.ndim != 3
        or q.shape[:2] != (1, 12 * SITES)
        or q.size(-1) % heads
    ):
        raise ValueError("Expected twelve aligned 12 x 16 maps")

    # Sixteen sites distributed over the portrait. The calibrated transport
    # is an estimate along time, not the full attention of a spatial head.
    def sample(t):
        x = t.view(12, 12, 16, heads, -1)[:, 1::3, 2::4]
        return x.permute(1, 2, 3, 0, 4).reshape(16, heads, 12, -1).float()

    a = sample(q)
    return ((a @ sample(k).transpose(-1, -2)) * a.size(-1) ** -0.5).softmax(-1)


class Thermostat:
    def __init__(self):
        self.saved = {}
        self.gains = None

    def read(self, key, q, k, _v, heads, y):
        step, index = key
        if not step and index % 4 == 0:
            self.saved[index // 4] = temporal(q, k, heads)
        return y

    def finish(self):
        if len(self.saved) != LAYERS:
            raise ValueError("Not all video blocks observed")
        data = torch.stack([self.saved[i] for i in range(LAYERS)]).cpu()
        self.saved.clear()
        estimate = tension(data).mean(1)
        if not np.isfinite(estimate.numpy()).all() or estimate.abs().max() > 1.0001:
            raise ValueError("Invalid entropy calculation")
        return estimate

    def stage(self, estimate, method, device):
        x = temperatures(estimate, method).to(device=device, dtype=torch.bfloat16)
        if self.gains is None:
            self.gains = x.contiguous()
        elif self.gains.shape != x.shape or self.gains.device != x.device:
            raise ValueError("Incompatible graph slots")
        else:
            self.gains.copy_(x)

    @contextmanager
    def install(self, engine):
        if self.gains is None or engine.branches:
            raise ValueError("Stage before graph capture")
        original = engine.prepare
        used = set()

        def prepare(cache, key, left, q, k, v):
            q, k, v = original(cache, key, left, q, k, v)
            step, index = key
            if step == 0 and index % 4 == 0 and q.size(1) == 12 * SITES:
                if (
                    left != 8 * SITES
                    or q.ndim != 3
                    or q.size(0) != 1
                    or q.dtype != self.gains.dtype
                ):
                    raise ValueError("Unexpected warmed attention")
                layer = index // 4
                gain = self.gains[layer]
                current = q[:, left:].reshape(1, 4 * SITES, len(gain), -1)
                fresh = current * gain.view(1, 1, -1, 1)
                q = torch.cat((q[:, :left], fresh.flatten(2)), 1)
                used.add(layer)
            return q, k, v

        with patch.object(engine, "prepare", prepare):
            yield
        if used != set(range(LAYERS)):
            raise ValueError("Unexpected attention coverage")
