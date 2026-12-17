"""Fold branch multiplication into addition without dropping BF16 roundoff.

Used at graph capture only. An eager multiply and add is still evaluated
on warm-up for each supported shape and validated against the CUDA path.
"""

from dataclasses import dataclass

import torch

from .rms import MAX_VIDEO_ROWS


class Modulation:
    def __init__(self, kernel):
        self.kernel = kernel
        self.verified = set()
        self.calls = 0

    def run(self, x, scale, offset, residual):
        if x.ndim != 3 or scale.ndim != 3 or offset.ndim != 3:
            raise ValueError("Expected 3D activation, scale and offset")
        batch, length, width = x.shape
        groups = scale.size(1)
        if (
            batch != 1
            or width not in (2048, 4096)
            or groups not in (1, 3)
            or length % groups
            or not 1 <= length <= MAX_VIDEO_ROWS
            or not x.is_cuda
            or not x.is_contiguous()
            or scale.shape != (1, groups, width)
            or (
                offset.shape != x.shape or not offset.is_contiguous()
                if residual
                else offset.shape != scale.shape
            )
            or any(
                v.device != x.device
                or v.dtype != torch.bfloat16
                or v.stride(2) != 1
                or v.stride(1) % 8
                or not 0 <= v.stride(1) < 2**30
                or v.data_ptr() % 16
                for v in (x, scale, offset)
            )
        ):
            raise ValueError(
                f"Unsupported modulation layout: {x.shape}, {scale.shape}, {offset.shape}, {x.dtype}"
            )
        out = torch.empty_like(x)
        code = self.kernel(
            out.data_ptr(),
            x.data_ptr(),
            scale.data_ptr(),
            offset.data_ptr(),
            scale.stride(1) // 8,
            offset.stride(1) // 8,
            width // 8,
            length // groups,
            groups,
            int(residual),
            torch.cuda.current_stream(x.device).cuda_stream,
        )
        if code:
            raise RuntimeError(f"Failed grouped modulation launch: {code}")
        self.calls += 1
        key = (x.shape, groups, scale.stride(1), offset.stride(1), residual)
        if key not in self.verified:
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("Unverified grouped modulation")
            mul = x.unflatten(1, (groups, -1)) * scale.unsqueeze(2)
            result = (
                mul.flatten(1, 2) + offset
                if residual
                else (mul + offset.unsqueeze(2)).flatten(1, 2)
            )
            if not torch.equal(result, out):
                raise ValueError("Grouped BF16 operation changed activations")
            self.verified.add(key)
        return out


@dataclass
class Product:
    op: Modulation
    x: torch.Tensor
    rows: torch.Tensor

    def __add__(self, shift):
        if not isinstance(shift, MapRows) or self.op is not shift.op:
            raise ValueError("Missing modulation shift")
        return self.op.run(self.x, self.rows, shift.rows, False)

    def __radd__(self, skip):
        return self.op.run(self.x, self.rows, skip, True)


@dataclass
class MapRows:
    op: Modulation
    rows: torch.Tensor

    def __radd__(self, x):
        if not isinstance(x, int) or x != 1:
            raise ValueError("Only one plus scale is defined")
        return MapRows(self.op, 1 + self.rows)

    def __rmul__(self, x):
        return Product(self.op, x, self.rows)
