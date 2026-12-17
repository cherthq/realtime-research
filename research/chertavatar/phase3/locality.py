"""Inference-only audio locality probe, inspired by EmbodiedHead.

The audio stream is 25 Hz. Each video latent covers eight audio tokens.
The experiment changes the attention neighborhood, never the timestamp,
PCM offset, solver, user audio, or seven-tick input budget.
"""

import torch
from torch.nn.functional import scaled_dot_product_attention

# Early and middle layers only. Last layers still receive all the cues.
ARMS = {
    "local0": (0.0, 0.0),
    "local": (0.30, 0.0),
    "localfull": (1.0, 0.0),
    "past": (0.0, 0.45),
}


def window(device):
    # All bounds are measured in *token positions*. They are not sample
    # timestamps. The VAE can still convey information beyond this band.
    left = 64 + 8 * torch.arange(4, device=device).view(4, 1)
    token = torch.arange(96, device=device).view(1, 96)
    radius = 2
    nearby = (left - radius <= token) & (token <= left + 7 + radius)
    no_far_future = token <= left + 7 + radius
    return nearby, no_far_future


class LocalAudio:
    """Two local residuals, sharing the original projections, for ablation only."""

    def __init__(self, b):
        self.masks = tuple(x.repeat_interleave(192, dim=0) for x in window(b.device))
        self.gain = torch.zeros(2, device=b.device, dtype=torch.float32)

    def select(self, method):
        for i, w in enumerate(ARMS[method]):
            self.gain[i].fill_(w)

    def __call__(self, key, q, k, v, heads, value):
        layer, path = divmod(key[1], 4)
        if path != 2 or layer not in range(8, 36, 2) or k.size(1) != 96:
            return value
        n = min(q.size(1), 768)
        if n not in (384, 768):
            raise ValueError("Unexpected current video query shape")

        def arrange(x):
            return x.view(1, x.size(1), heads, -1).transpose(1, 2)

        # Restrict only the currently denoised video queries. Existing
        # prefix tensors, old queries and audio updates remain untouched.
        active = value[:, -n:].float()
        delta = torch.zeros_like(active)
        for index, mask in enumerate(self.masks):
            y = (
                scaled_dot_product_attention(
                    arrange(q[:, -n:]), arrange(k), arrange(v), attn_mask=mask[-n:]
                )
                .transpose(1, 2)
                .reshape_as(active)
            )
            delta.add_((y.float() - active) * self.gain[index])
        out = value.clone()
        out[:, -n:].copy_(active + delta)
        return out
