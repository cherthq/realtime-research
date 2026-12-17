"""Write both temporal neighbours while producing the convolution input.

Research-only. The original modules, weights and upstream checkpoint are
unchanged. An incompatible block always remains on its existing path.
"""

import copy
import ctypes as ct
import math
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

from phase3.decoder import operations
from phase3.pixels import supports
from phase3.rms import library

CHANNEL = torch.channels_last_3d


def launch():
    fn = library(Path(__file__).with_name("packed_border.cu")).border
    fn.argtypes = (
        [ct.c_void_p] * 3 + [ct.c_int] * 4 + [ct.c_float, ct.c_int, ct.c_void_p]
    )
    fn.restype = ct.c_int
    return fn


def replicate(x):
    """Match noncausal padding and autocast at the *next* convolution."""
    x = x.to(torch.bfloat16)
    return torch.cat((x[:, :, :1], x, x[:, :, -1:]), dim=2)


class Borders:
    def __init__(self, decoder, fn, *, channel):
        self.channel = channel
        self.fn = fn
        self.checks = {}
        self.counts = Counter()
        self.conv = {}
        for block, _ in operations(decoder):
            if type(block).__name__ != "ResnetBlock3D":
                continue
            if not self.supported(block):
                continue
            kernels = [block.conv1.conv, block.conv2.conv]
            if channel:
                kernels = [
                    torch.nn.utils.convert_conv3d_weight_memory_format(
                        copy.deepcopy(op), CHANNEL
                    )
                    for op in kernels
                ]
            self.conv[block] = kernels
        if not self.conv:
            raise ValueError("No eligible residual convolutions")

    @staticmethod
    def supported(b):
        return (
            b.in_channels == b.out_channels
            and b.in_channels in (64, 128, 256, 512)
            and isinstance(b.norm3, torch.nn.Identity)
            and isinstance(b.conv_shortcut, torch.nn.Identity)
            and isinstance(b.non_linearity, torch.nn.SiLU)
            and not b.non_linearity.inplace
            and all(
                norm.dim == 1 and math.isfinite(norm.eps) and norm.eps > 0
                for norm in (b.norm1, b.norm2)
            )
        )

    def compute(self, x, eps):
        _, c, t, h, w = x.shape
        plane = h * w
        size = t * plane
        if self.channel:
            if not x.is_contiguous(memory_format=CHANNEL):
                raise ValueError("Wrong channel stride")
            work = None
        else:
            if not supports(x):
                raise ValueError("Wrong temporal stride")
            work = torch.empty(size, device=x.device, dtype=torch.float32)
        if not (
            x.is_cuda
            and x.device.index == torch.cuda.current_device()
            and x.size(0) == 1
            and c in (64, 128, 256, 512)
            and min(t, h, w) > 0
            and plane % 4 == 0
            and x.dtype in (torch.float32, torch.bfloat16)
            and (t + 2) * plane * c < 2**31
            and x.data_ptr() % 16 == 0
            and not torch.is_grad_enabled()
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        ):
            raise ValueError("Unverified memory geometry or precision")
        order = CHANNEL if self.channel else torch.contiguous_format
        out = torch.empty(
            (1, c, t + 2, h, w),
            device=x.device,
            dtype=torch.bfloat16,
            memory_format=order,
        )
        status = self.fn(
            x.data_ptr(),
            out.data_ptr(),
            work.data_ptr() if work is not None else None,
            size,
            x.stride(1),
            c,
            plane,
            eps,
            int(x.dtype == torch.float32),
            torch.cuda.current_stream(x.device).cuda_stream,
        )
        if status:
            raise RuntimeError(f"Border write failed with CUDA code {status}")
        return out

    def norm(self, x, norm, act):
        if self.channel:
            x = x.contiguous(memory_format=CHANNEL)
        elif not supports(x):
            self.counts["unsupported"] += 1
            return replicate(act(norm(x)))
        key = (tuple(x.shape), x.stride(), x.dtype, x.device, norm.eps)

        def baseline():
            y = replicate(act(norm(x.contiguous())))
            return y.contiguous(memory_format=CHANNEL) if self.channel else y

        if key not in self.checks:
            oracle = baseline()
            value = self.compute(x, norm.eps)
            self.checks[key] = torch.equal(oracle, value)
            if not self.checks[key]:
                self.counts["fallback"] += 1
                return oracle
        elif not self.checks[key]:
            self.counts["fallback"] += 1
            return baseline()
        else:
            value = self.compute(x, norm.eps)
        self.counts["fused"] += 1
        return value

    def residual(self, block):
        first, second = self.conv[block]

        def forward(input_tensor, causal=True, timestep=None, generator=None):
            if causal or timestep is not None:
                raise ValueError("Expected the frozen symmetric decoder")
            x = input_tensor
            if self.channel:
                x = x.contiguous(memory_format=CHANNEL)
            y = first(self.norm(x, block.norm1, block.non_linearity))
            y = second(self.norm(y, block.norm2, block.non_linearity))
            return x + y

        return forward

    @contextmanager
    def install(self, decoder):
        with ExitStack() as stack:
            seen = set()
            for block, _ in operations(decoder):
                if block in self.conv:
                    seen.add(block)
                    stack.enter_context(
                        patch.object(block, "forward", self.residual(block))
                    )
                elif self.channel and type(block).__name__ in (
                    "DepthToSpaceUpsample",
                    "ResnetBlock3D",
                ):
                    stack.callback(
                        block.register_forward_pre_hook(contiguous, prepend=True).remove
                    )
            if seen != set(self.conv):
                raise ValueError("Incompatible decoder")
            if self.channel:
                stack.callback(
                    decoder.conv_norm_out.register_forward_pre_hook(
                        contiguous, prepend=True
                    ).remove
                )
            yield

    def summary(self):
        return {
            **self.counts,
            "verified": sum(self.checks.values()),
            "shapes": len(self.checks),
            "blocks": len(self.conv),
        }


def contiguous(module, args):
    return (args[0].contiguous(), *args[1:])
