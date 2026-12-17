"""Avoid an expanded FP32 volume between decoder normalization and activation.

The symmetric convolution following the activation runs under BF16 autocast.
Check the exact input to that convolution against the unfused path before
using a shape. The final decoder norm, which has other consumers, is untouched.
"""

import ctypes as ct
import math
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

from .decoder import operations
from .rms import library


def supports(x):
    if x.ndim != 5 or x.size(0) != 1 or x.size(1) not in (64, 128, 256, 512):
        return False
    n, h, w = x.shape[2:]
    return (
        x.is_cuda
        and x.dtype in (torch.float32, torch.bfloat16)
        and x.stride()[2:] == (h * w, w, 1)
        and x.data_ptr() % 16 == 0
        and 0 < n * h * w <= x.stride(1)
        and x.stride(1) * x.size(1) < 2**31
        and (n * h * w) % 4 == x.stride(1) % 4 == 0
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
        and torch.cuda.current_device() == x.device.index
        and not torch.is_grad_enabled()
    )


class PixelFusion:
    def __init__(self):
        self.fn = library(Path(__file__).with_suffix(".cu")).pixels
        self.fn.argtypes = (
            [ct.c_void_p] * 3 + [ct.c_int] * 3 + [ct.c_float, ct.c_int, ct.c_void_p]
        )
        self.fn.restype = ct.c_int
        self.checks = {}
        self.counts = Counter()

    def evaluate(self, x, eps):
        out = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
        work = torch.empty(x.shape[2:], device=x.device, dtype=torch.float32)
        code = self.fn(
            x.data_ptr(),
            work.data_ptr(),
            out.data_ptr(),
            work.numel(),
            x.stride(1),
            x.size(1),
            eps,
            int(x.dtype == torch.float32),
            torch.cuda.current_stream(x.device).cuda_stream,
        )
        if code:
            raise RuntimeError(f"Pixel kernel launch failed: {code}")
        return out

    def fused(self, norm, activation):
        original = norm.forward
        eps = norm.eps
        if norm.dim != 1 or not math.isfinite(eps) or eps <= 0:
            raise ValueError("Unsupported normalization")

        def run(x):
            if not supports(x):
                self.counts["unsupported"] += 1
                return activation(original(x))
            key = (tuple(x.shape), x.stride(), x.device, x.dtype, eps)
            result = None
            if key not in self.checks:
                result = self.evaluate(x, eps)
                raw = activation(original(x))
                self.checks[key] = torch.equal(raw.to(result.dtype), result)
                if not self.checks[key]:
                    self.counts["fallback"] += 1
                    return raw
            if self.checks[key]:
                self.counts["fused"] += 1
                return self.evaluate(x, eps) if result is None else result
            self.counts["fallback"] += 1
            return activation(original(x))

        return run

    @contextmanager
    def install(self, decoder):
        with ExitStack() as stack:
            n = 0
            for block, _ in operations(decoder):
                if type(block).__name__ != "ResnetBlock3D":
                    continue
                if (
                    not isinstance(block.non_linearity, torch.nn.SiLU)
                    or block.non_linearity.inplace
                ):
                    raise ValueError("Unsupported decoder activation")
                for norm in (block.norm1, block.norm2):
                    apply = self.fused(norm, block.non_linearity.forward)
                    stack.enter_context(patch.object(norm, "forward", apply))
                    n += 1
                stack.enter_context(
                    patch.object(block.non_linearity, "forward", lambda x: x)
                )
            if n == 0:
                raise ValueError("Missing decoder normalization")
            yield

    def summary(self):
        return {
            **dict(self.counts),
            "verified": sum(self.checks.values()),
            "signatures": {str(k): v for k, v in self.checks.items()},
        }
