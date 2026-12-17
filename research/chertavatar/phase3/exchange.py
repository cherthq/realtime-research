"""Exchange active and inactive cue projections at fixed CUDA graph addresses."""

import ctypes as ct
import itertools
from pathlib import Path

import torch

from .rms import library


def entries(tensors, device):
    addresses = []
    for x in tensors:
        if (
            x.dtype != torch.bfloat16
            or x.device != device
            or not x.is_contiguous()
            or x.data_ptr() % 16
            or x.numel() % 8
            or not 0 < x.numel() < 2**31
        ):
            raise ValueError("Unexpected cue storage")
        addresses.append((x.data_ptr(), x.numel() // 8))
    return addresses


class Exchange:
    """Build one immutable table per physical bank. Launch once per change."""

    def __init__(self, active, banks):
        if len(banks) != 2 or not 0 < len(active) <= 65535:
            raise ValueError("Expected two inactive banks")
        self.device = active[0].device
        if (
            self.device.type != "cuda"
            or self.device.index != torch.cuda.current_device()
        ):
            raise ValueError("Expected the current CUDA device")
        self.live = active
        self.buffers = banks.copy()
        self.addresses = {}
        self.width = {}
        base = entries(active, self.device)
        all_rows = list(base)
        for tensors in banks.values():
            original = entries(tensors, self.device)
            all_rows.extend(original)
            rows = []
            for (a, n), (b, size) in zip(base, original, strict=True):
                if size != n:
                    raise ValueError("Incompatible bank pair")
                rows.append((a, b, n))
            self.addresses[id(tensors)] = torch.tensor(
                rows, dtype=torch.int64, device=self.device
            )
            self.width[id(tensors)] = max(row[2] for row in rows)
        check = sorted(all_rows)
        if any(a + 16 * n > b for (a, n), (b, _) in itertools.pairwise(check)):
            raise ValueError("Aliased bank storage")
        self.kernel = library(Path(__file__).with_name("swap.cu")).exchange_cues
        self.kernel.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
        self.kernel.restype = ct.c_int

    def __call__(self, active, src):
        if (
            active is not self.live
            or id(src) not in self.addresses
            or self.device.index != torch.cuda.current_device()
        ):
            raise ValueError("Unknown swap request")
        table = self.addresses[id(src)]
        code = self.kernel(
            table.data_ptr(),
            len(active),
            self.width[id(src)],
            torch.cuda.current_stream(self.device).cuda_stream,
        )
        if code:
            raise RuntimeError(f"Profile exchange failed: {code}")
