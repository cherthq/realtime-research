"""Compare the response of repeated reference tokens to other latent groups.

The first solver pass still has the full attention graph. For each transformer
block we observe the increments from text attention and the video MLP. The
first four latent maps are the anchor, the next four are recent motion and
the last four are the new window. A delta is measured at a fixed position.
"""

from contextlib import ExitStack, contextmanager
from functools import partial

import torch


def refresh(cached, actual, count):
    """Use newly computed residuals on the last one or two of four maps."""
    if count not in {0, 1, 2} or cached.ndim != 3 or cached.size(0) != 4:
        raise ValueError("Expected four anchor maps")
    if not count:
        return cached
    if actual.shape != (count, *cached.shape[1:]):
        raise ValueError("Missing fresh maps")
    # Correction is relative to the same spatial cell at calibration time.
    # With two maps, use the two different temporal phases independently.
    d = actual - cached[-count:]
    past = cached[:-count].view(-1, count, *cached.shape[1:])
    return torch.cat(((past + d).flatten(0, 1), actual))


def errors(base, current):
    """Normalized RMS on equally sized supports. Keep fresh maps out of estimates."""
    if base.shape != current.shape or base.ndim != 4 or base.shape[:2] != (3, 4):
        raise ValueError("Expected three groups with four positions each")
    a, x = base[0], current[0]
    predictions = torch.stack((a, refresh(a, x[-1:], 1), refresh(a, x[-2:], 2)))
    truth = x[:2].float()
    norm = truth.norm().clamp_min(1e-9)
    result = {
        "fixed": (predictions[0, :2].float() - truth).norm() / norm,
        "one": (predictions[1, :2].float() - truth).norm() / norm,
        "two": (predictions[2, :2].float() - truth).norm() / norm,
        "unchanged": (a == x).all(dim=-1).float().mean(),
    }
    for i, key in enumerate(("ref", "recent", "active")):
        y = current[i].float()
        result[key] = (base[i].float() - y).norm() / y.norm().clamp_min(1e-9)
    return result


def places(model):
    if len(model.transformer_blocks) != 48:
        raise ValueError("Expected the pinned 48-layer checkpoint")
    for i, block in enumerate(model.transformer_blocks):
        yield (i, "mlp"), block.ff
        yield (i, "text"), block.attn2


class Recorder:
    """Writes a fixed batch of outputs within the captured front graph only."""

    def __init__(self, width):
        if width < 1 or width % 4:
            raise ValueError("Anchor map shape")
        self.width = width
        self.outputs = {}

    def save(self, key, _layer, _input, y):
        if y.ndim != 3 or y.shape[1] != 3 * self.width:
            return
        if y.size(0) != 1 or y.dtype != torch.bfloat16:
            raise ValueError("Unexpected output format")
        if key not in self.outputs:
            self.outputs[key] = torch.empty_like(
                y, memory_format=torch.contiguous_format
            )
        self.outputs[key].copy_(y)

    @contextmanager
    def collect(self, model):
        with ExitStack() as hooks:
            for key, module in places(model):
                hooks.enter_context(
                    module.register_forward_hook(partial(self.save, key))
                )
            yield

    def read(self):
        if len(self.outputs) != 96:
            raise ValueError("Incomplete reference probe")
        return {k: v.view(3, 4, self.width // 4, -1) for k, v in self.outputs.items()}
