"""Training-free control inspired by Reference Forcing's value correction.

Use *only* the known historical K/V rows of the current attention call.
There is no learned gate or independent reference network. Compute one
coarse match per spatial position after pooling the four temporal latents.
Only modify values that the layer reads. Replacing saved checkpoint tensors
in place would corrupt alternate continuations. See PHASE3.md for limits.
"""

import torch
import torch.nn.functional as F

from .spectral import LAYERS, spatial_filter

POSITIONS = 12 * 16
SPAN = POSITIONS * 4
WEIGHTS = {
    "balance": (0, 0, 0),
    "staticV": (0.25, 0, 0),
    "pairV": (0, 0.25, 0),
    "smoothV": (0, 0, 0.25),
}


def correspondence(sink, recent):
    """One-to-one or unmatched. Never materialize a full token attention map."""
    if sink.shape != recent.shape or sink.ndim != 2:
        raise ValueError("Expected matching pooled spatial feature maps")
    keys = F.normalize(torch.stack((recent, sink)).float(), dim=-1)
    scores = keys[0] @ keys[1].T
    choices = scores.argmax(1)
    reverse = scores.argmax(0)
    mutual = reverse.index_select(0, choices) == torch.arange(
        recent.shape[0], device=recent.device
    )
    return choices, mutual


class ValueAnchor:
    def __init__(self, device):
        self.weights = torch.zeros(3, device=device, dtype=torch.float32)
        self.kernel = spatial_filter(device)
        self.coverage = torch.zeros((2, len(LAYERS)), device=device)
        self.counter = torch.zeros_like(self.coverage)

    def select(self, name):
        # Scalar fills avoid host pointers captured in the graphs.
        for i, g in enumerate(WEIGHTS[name]):
            self.weights[i].fill_(g)

    def statistics(self):
        n = self.counter.detach().cpu()
        if not n.min().gt(0):
            raise ValueError("Missing window/layer in anchor probe")
        return (self.coverage.detach().cpu() / n).tolist()

    def __call__(self, key, left, k, v):
        step, index = key
        layer, path = divmod(index, 4)
        if step or path or layer not in LAYERS or left != 2 * SPAN:
            return v
        if (
            k.shape != v.shape
            or k.ndim != 3
            or k.size(0) != 1
            or k.size(1) - left not in (SPAN, SPAN // 2)
        ):
            raise ValueError("Expected two historical and one whole or half block")

        # Four time points share a single shift. Unmatched temporal
        # differences are retained, up to BF16 rounding.
        def compress(x):
            return (
                x[0, :left]
                .view(2, 4, POSITIONS, -1)
                .mean(1, dtype=torch.float32)
                .unbind(0)
            )

        sink, recent = compress(k)
        match, mask = correspondence(sink, recent)
        # Diagnostics are write-only. No correction depends on their past.
        slot = int(k.size(1) - left == SPAN // 2), LAYERS.index(layer)
        self.coverage[slot].add_(mask.float().mean())
        self.counter[slot].add_(1)
        anchor, history = compress(v)
        same = anchor - history
        matched = (anchor.index_select(0, match) - history) * mask[:, None]
        edit = (
            self.weights[0] * same
            + self.weights[1] * matched
            + self.weights[2] * (self.kernel @ matched)
        )
        core = v[:, SPAN:left]
        x = core.view(1, 4, POSITIONS, -1).float() + edit
        return torch.cat((v[:, :SPAN], x.to(v.dtype).view_as(core), v[:, left:]), dim=1)
