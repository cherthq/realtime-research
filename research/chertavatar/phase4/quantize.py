"""Optional Triton kernel for the pinned H100 experiment, never imported by CI."""

import triton
import triton.language as tl


@triton.jit
def pack_rows(X, Y, Scale, Channels: tl.constexpr, Gelu: tl.constexpr):
    """One scale per row and optional tanh GeLU, including a BF16 boundary."""
    row = tl.program_id(0)
    i = row * Channels + tl.arange(0, Channels)
    x = tl.load(X + i).to(tl.float32)
    if Gelu:
        # Same approximation as LTX GELUApprox. Fuse normalization of its
        # result with the nonlinearity. Keep the source rounding boundary.
        a = 0.7978845608028654 * (x + 0.044715 * x * x * x)
        f = tl.inline_asm_elementwise(
            "tanh.approx.f32 $0, $1;",
            constraints="=f,f",
            args=[a],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        x = (0.5 * x * (1.0 + f)).to(tl.bfloat16).to(tl.float32)
    peak = tl.maximum(tl.max(tl.abs(x), 0), 1.0e-12)
    out = tl.maximum(-448.0, tl.minimum(448.0, x * (448.0 / peak)))
    tl.store(Y + i, out.to(tl.float8e4nv))
    tl.store(Scale + row, peak * (1.0 / 448.0))


def pack(x, gelu):
    import torch

    if (
        x.ndim != 2
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or x.shape[1] not in (4096, 16384)
        or not x.shape[0]
    ):
        raise ValueError("Unexpected video MLP tensor")
    m, k = x.shape
    y = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    s = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    pack_rows[(m,)](x, y, s, k, gelu, num_warps=4 if k == 4096 else 8)
    return y, s
