"""Refresh a subset of reference maps during the first front solver pass.

This experiment requires fixed speaking prompts. The denoiser still updates
every motion query, the active rows and both modalities of self and cross
attention. The approximation is confined to selected video MLP and text
attention residuals. The graphs are private to the renderer. No forward
patch survives capture.
"""

from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import torch

from .reuse import places, refresh


def substitute(original, anchor, count, x, *args, **kw):
    if anchor.size(0) != 4 or anchor.ndim != 3 or count not in (0, 1, 2):
        raise ValueError("Invalid anchor")
    height = anchor.size(1)
    width = 4 * height
    if x.ndim != 3 or x.shape[1] != 3 * width:
        return original(x, *args, **kw)
    if (
        x.shape != (1, 3 * width, anchor.shape[2])
        or x.dtype != anchor.dtype
        or not x.is_contiguous()
        or not anchor.is_contiguous()
    ):
        raise ValueError("Unqualified activation layout")
    if args or set(kw) - {"mask", "context"}:
        raise ValueError("Positional attention requires fresh query coordinates")
    mask = kw.get("mask")
    if mask is not None and mask.ndim >= 3 and mask.size(-2) != 1:
        raise ValueError("Cannot reuse a query-varying attention mask")
    # Only the leading (reference) rows are candidates. No reference work
    # is skipped inside the transformer self or audiovisual attention.
    keep = height * count
    result = original(x[:, width - keep :], **kw)
    if result.dtype != x.dtype or result.shape != (1, 2 * width + keep, x.shape[-1]):
        raise ValueError("Unexpected branch output geometry")
    latest = result[0, :keep].reshape(count, height, x.shape[-1])
    prediction = refresh(anchor, latest, count)
    return torch.cat((prediction.flatten(0, 1)[None], result[:, keep:]), dim=1)


class Protected:
    """Fixed addresses for graph replay. Stage only a pre-call silent reference."""

    def __init__(self, selected, count):
        if (
            not selected
            or len(set(selected)) != len(selected)
            or count not in (0, 1, 2)
        ):
            raise ValueError("No qualified reuse set")
        self.selected = tuple(selected)
        self.count = count
        self.keys = {}
        self.hits = Counter()
        self.active = None

    def stage(self, source, identity):
        if self.active is not None and set(self.keys) != set(self.selected):
            raise ValueError("Missing captured addresses")
        for key in self.selected:
            src = source[key]
            if src.size(0) != 4 or src.ndim != 3 or src.dtype != torch.bfloat16:
                raise ValueError("Bad reference")
            if key not in self.keys:
                self.keys[key] = src.contiguous().clone()
            else:
                target = self.keys[key]
                if target.shape != src.shape or target.device != src.device:
                    raise ValueError("The calibration shape or device changed")
                target.copy_(src)
        self.active = identity

    @property
    def bytes(self):
        return sum(v.numel() * v.element_size() for v in self.keys.values())

    def apply(self, key, original, x, *args, **kw):
        anchor = self.keys[key]
        if x.ndim == 3 and x.shape[1] == 12 * anchor.shape[1]:
            self.hits[key] += 1
        return substitute(original, anchor, self.count, x, *args, **kw)

    @contextmanager
    def install(self, model):
        if self.active is None:
            raise ValueError("Stage a qualified reference before capture")
        self.hits.clear()
        with ExitStack() as stack:
            for key, module in places(model):
                if key in self.keys:
                    if key[0] in (0, 24, 47):
                        raise ValueError("Never change sampler adapter sites")
                    hook = partial(self.apply, key, module.forward)
                    stack.enter_context(patch.object(module, "forward", hook))
            yield
        if set(self.hits) != set(self.selected) or len(set(self.hits.values())) != 1:
            raise ValueError("Incomplete anchor interception")
