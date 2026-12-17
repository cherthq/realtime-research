"""Anchor the unspoken motion during a speculative eight-tick repair.

The unpublished suffix already exists. Keep just one 12x16 video grid after
each Euler update. Do not use its sound as the target of the silence branch.
This intervention deliberately retains visual evidence of the earlier plan.
"""

from contextlib import contextmanager
from unittest.mock import patch

from .tangent import preserve_lips

ARMS = (
    "original",
    "repair",
    "smallSlope",
    "upperPath",
    "uniformCode",
    "halfCode",
    "firstCode",
    "lastCode",
    "bothCode",
)
MIXED = ("cutreturn", "cutbrake")
COMBINED = (
    "original",
    "repair",
    "smallSlope",
    "upperPath",
    "uniformCode",
    "bothCode",
    "easeOnly",
    "easeLater",
    "easeBoth",
)
JOBS = ("cutcode", "cutsteady", *MIXED)
AREA = 12 * 16


def masks(region, device):
    import torch

    def field(up):
        x = 2 * preserve_lips(region, (12, 16), up=up)
        return (
            torch.as_tensor(x, dtype=torch.float32, device=device)
            .reshape(1, AREA, 1)
            .contiguous()
        )

    outer = field(False)
    return {
        "upperPath": (field(True),) * 2,
        "uniformCode": (outer.mean().expand_as(outer),) * 2,
        "halfCode": (outer * 0.5,) * 2,
        "firstCode": (outer, None),
        "lastCode": (None, outer),
        "bothCode": (outer, outer),
    }


class Trajectory:
    """One in-flight request. The serial owner must restore that same parent."""

    def __init__(self, phase):
        if phase not in (0, 16):
            raise ValueError("Expected an intact speech packet")
        self.offset = phase // 8 + 1
        self.saved = []

    @property
    def nbytes(self):
        return sum(v.numel() * v.element_size() for v in self.saved)

    def update(self, x, step, weights):
        import torch

        if x.shape != (1, 12 * AREA, 128) or step not in (0, 1):
            raise ValueError("Expected two updates on a warmed 512x384 video window")
        # The current chunk is the final four video grids of the window.
        base = (8 + self.offset) * AREA
        view = x[:, base : base + AREA]
        if weights is None:
            if step != len(self.saved):
                raise ValueError("Only one unedited trajectory may be stored")
            self.saved.append(view.clone())
        else:
            if len(self.saved) != 2 or len(weights) != 2:
                raise ValueError("Require a complete trajectory and weight pair")
            w = weights[step]
            if w is not None:
                if w.shape != (1, AREA, 1) or w.device != x.device:
                    raise ValueError("Unexpected grid")
                view.copy_(torch.lerp(view.float(), self.saved[step].float(), w))
        return x

    @contextmanager
    def install(self, weights=None):
        import history

        post = history.worker.post_process_latent
        count = 0

        def apply(*args, **kwargs):
            nonlocal count
            result = post(*args, **kwargs)
            count += 1
            # The first invocation is the prediction, the second is the
            # updated state that becomes the input to the next solver step.
            if count % 2 == 0:
                return self.update(result, count // 2 - 1, weights)
            return result

        with patch.object(history.worker, "post_process_latent", apply):
            yield
        if count != 4:
            raise ValueError("Unexpected Euler callback order")
