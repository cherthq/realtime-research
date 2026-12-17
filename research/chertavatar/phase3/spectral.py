"""Low-frequency attention residual for a *diagnostic*, never enabled by default.

FreqForcing uses an independent frozen anchor KV bank, a 3D Gaussian
filter and four-step Self-Forcing. Here we deliberately use only the
existing first chunk in AvatarForever, the high-noise step and a few
layers. This is not a causal cache of early projected keys. Sink
features are recomputed in context on the first pass of each block.
"""

import math

import torch
from torch.nn.functional import scaled_dot_product_attention

LAYERS = tuple(range(2, 48, 4))


def spatial_filter(device, sigma=0.125):
    """192 by 192 real-valued operator on the 12 by 16 latent lattice.

    Build it once. Symmetric (DCT-II) boundary conditions avoid carrying
    left-edge colors onto the right edge. The temporal filter keeps
    only the DC residual, so every query tick gets the same correction.
    """

    def axis(n):
        i = torch.arange(n, dtype=torch.float64)
        basis = ((math.pi / n) * i[:, None] * (i + 0.5)).cos() * math.sqrt(2 / n)
        basis[0] *= math.sqrt(0.5)
        gain = torch.exp(-0.5 * (i / (2 * n * sigma)).square())
        return (basis.T * gain) @ basis

    if not 0 < sigma < 1:
        raise ValueError("Frequency width out of range")
    return torch.kron(axis(12), axis(16)).to(device=device, dtype=torch.float32)


def lowpass(x, filt):
    b, n, d = x.shape
    if n % 192 or filt.shape != (192, 192):
        raise ValueError("Unexpected spatial lattice")
    # DC over time. This residual cannot pull movement toward a
    # particular temporal sample within the same operation.
    avg = x.reshape(b, n // 192, 192, d).mean(1)
    return (filt @ avg).unsqueeze(1)


class SinkResidual:
    def __init__(self, b):
        self.filt = spatial_filter(b.device)
        self.gain = torch.zeros((), dtype=torch.float32, device=b.device)

    def select(self, gain):
        if not 0 <= gain <= 0.4:
            raise ValueError("Unexpected strength")
        self.gain.fill_(gain)

    def __call__(self, key, q, k, v, heads, value):
        step, index = key
        layer, path = divmod(index, 4)
        if step or path or layer not in LAYERS or k.shape[1] != 2304:
            return value
        width = min(768, q.shape[1])
        if width not in (384, 768) or value.dtype != torch.bfloat16:
            raise ValueError("Expected two or four current video latents")

        def arrange(x):
            return x.view(1, x.shape[1], heads, -1).transpose(1, 2)

        anchor = (
            scaled_dot_product_attention(
                arrange(q[:, -width:]), arrange(k[:, :768]), arrange(v[:, :768])
            )
            .transpose(1, 2)
            .reshape(1, width, -1)
        )
        local = value[:, -width:].float()
        delta = lowpass(anchor.float() - local, self.filt)
        new = (local.view(1, -1, 192, local.shape[-1]) + self.gain * delta).view_as(
            local
        )
        out = value.clone()
        out[:, -width:].copy_(new)
        return out
