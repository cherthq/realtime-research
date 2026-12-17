"""Isolated test implementations of the frozen video MLP.

No parameter is replaced. The graph retains its own packed copy of every
matrix it uses. Recreate the graph for any new model, device or activation.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

MODES = ("bf16", "epilogue", "row", "fused", "fast", "up", "down")
DIM = 4096


def reference_pack(x):
    """Calibrate a separate dequantization scale per output channel."""
    if x.ndim != 2 or not x.is_floating_point() or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError("Need a nonempty 2D matrix")
    a = x.float()
    peak = a.abs().amax(1, keepdim=True).clamp(min=1.0e-12)
    q = (a * (448.0 / peak)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.contiguous(), peak / 448.0


def validate(a, b):
    for module, d in ((a, DIM), (b, 4 * DIM)):
        if type(module) is not torch.nn.Linear or module.bias is None:
            raise ValueError("Expected two unwrapped affine projections")
        weight = module.weight
        if (
            weight.shape != (DIM * 5 - d, d)
            or module.bias.shape != (weight.shape[0],)
            or weight.is_meta
            or weight.device != module.bias.device
            or weight.device != a.weight.device
            or weight.dtype != torch.bfloat16
            or module.bias.dtype != weight.dtype
            or not weight.is_contiguous()
            or not module.bias.is_contiguous()
        ):
            raise ValueError("Unexpected precision or dimensions")


@dataclass
class Matrix:
    weight: torch.Tensor
    scale: torch.Tensor
    bias: torch.Tensor

    @classmethod
    def build(cls, layer):
        if (
            not torch.isfinite(layer.weight).all()
            or not torch.isfinite(layer.bias).all()
        ):
            raise ValueError("Nonfinite matrix")
        q, s = reference_pack(layer.weight.detach())
        return cls(q.t(), s.t(), layer.bias.detach())

    def __call__(self, x, *, gelu=False, fast=False):
        from .quantize import pack

        q, scale = pack(x, gelu)
        return torch._scaled_mm(
            q,
            self.weight,
            scale,
            self.scale,
            bias=self.bias,
            out_dtype=torch.bfloat16,
            use_fast_accum=fast,
        )


class MLP:
    """Private graph variant with optional GeLU packing and one-leg controls."""

    def __init__(self, a, b, include=MODES):
        validate(a, b)
        self.a, self.b = a, b
        self.include = tuple(include)
        if not self.include or set(self.include) - set(MODES):
            raise ValueError("Unknown MLP variant")
        shared = {"row", "fused", "fast"}
        if set(self.include) & (shared | {"up"}):
            self.expand = Matrix.build(a)
        if set(self.include) & (shared | {"down"}):
            self.contract = Matrix.build(b)

    def run(self, x, method):
        if (
            method not in self.include
            or x.shape[-1] != DIM
            or not x.is_contiguous()
            or x.dtype != torch.bfloat16
            or x.requires_grad
        ):
            raise ValueError("Unexpected input to the private inference MLP")
        shape = x.shape
        t = x.view(-1, DIM)
        fast = method == "fast"
        with torch.autocast(device_type="cuda", enabled=False):
            if method == "epilogue":
                y = torch.ops.aten._addmm_activation.default(
                    self.a.bias, t, self.a.weight.t(), use_gelu=True
                )
                return self.b(y).view(shape)
            u = self.a(t) if method in ("bf16", "down") else self.expand(t, fast=fast)
            if method in ("bf16", "up"):
                z = self.b(F.gelu(u, approximate="tanh"))
            elif method == "row":
                z = self.contract(F.gelu(u, approximate="tanh"))
            else:
                z = self.contract(u, gelu=True, fast=fast)
            return z.view(shape)


class Blocks:
    """Borrow the MLP only during CUDA graph construction. No mutable shared state."""

    def __init__(self, model, layers):
        self.model = model
        layers = tuple(layers)
        if (
            len(model.transformer_blocks) != 48
            or not layers
            or not set(layers) <= set(range(1, 47)) - {24}
            or len(layers) != len(set(layers))
        ):
            raise ValueError("Keep the frozen sampler sites and outer blocks")
        self.plans = {}
        self.bytes = 0
        for i in layers:
            block = model.transformer_blocks[i].ff
            if (
                type(block).__name__ != "FeedForward"
                or type(block.net[0]).__name__ != "GELUApprox"
                or type(block.net[1]) is not torch.nn.Identity
            ):
                raise ValueError("Unexpected LTX MLP")
            plan = self.plans[i] = MLP(
                block.net[0].proj, block.net[2], ("fast", "fused")
            )
            for side in (plan.expand, plan.contract):
                self.bytes += side.weight.nbytes + side.scale.nbytes

    def install(self, model, mode, *, selected=None):
        from contextlib import ExitStack
        from functools import partial
        from unittest.mock import patch

        if model is not self.model or mode not in ("fast", "fused"):
            raise ValueError("Different model or computation")
        layers = tuple(self.plans) if selected is None else tuple(selected)
        if (
            not layers
            or not set(layers) <= set(self.plans)
            or len(layers) != len(set(layers))
        ):
            raise ValueError("Unknown or repeated layer")
        with ExitStack() as context:
            for i in layers:
                plan = self.plans[i]
                block = model.transformer_blocks[i].ff
                if plan.a is not block.net[0].proj or plan.b is not block.net[2]:
                    raise ValueError("Model was replaced")
                context.enter_context(
                    patch.object(block, "forward", partial(plan.run, method=mode))
                )
            return context.pop_all()
