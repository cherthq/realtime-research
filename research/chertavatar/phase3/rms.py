"""Optional H100 normalization path. Only active during isolated graph preparation."""

import ctypes as ct
import subprocess
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

reference = torch.nn.functional.rms_norm

# One full 768 × 576 query has three groups of four spatial grids.
MAX_VIDEO_ROWS = 3 * 4 * (768 // 32) * (576 // 32)


def library(source):
    # The generated shared object is private and never a deployment dependency.
    with TemporaryDirectory(prefix="chertavatar-rms-") as tmp:
        lib = Path(tmp) / "rms.so"
        subprocess.run(
            [
                "nvcc",
                "-std=c++17",
                "-O3",
                "-arch=sm_90",
                "--fmad=false",
                "-shared",
                "-Xcompiler",
                "-fPIC",
                str(source),
                "-o",
                str(lib),
            ],
            check=True,
        )
        return ct.CDLL(str(lib))


def compile_kernel():
    module = library(Path(__file__).with_suffix(".cu"))
    kernel = module.rms
    kernel.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_float,
        ct.c_void_p,
    ]
    kernel.restype = ct.c_int
    rotate = module.rotate
    rotate.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 5 + [ct.c_void_p]
    rotate.restype = ct.c_int
    modulate = module.modulate
    modulate.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 6 + [ct.c_void_p]
    modulate.restype = ct.c_int
    return kernel, rotate, modulate


def supported(x, width, weight, eps):
    return (
        eps is not None
        and tuple(width) in ((2048,), (4096,))
        and x.ndim == 3
        and x.size(-1) == width[0]
        and x.shape[0] == 1
        and 16 <= x.shape[1] <= MAX_VIDEO_ROWS
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.data_ptr() % 8 == 0
        and (
            weight is None
            or (
                tuple(weight.shape) == tuple(width)
                and weight.device == x.device
                and weight.dtype == x.dtype
                and weight.is_contiguous()
                and weight.data_ptr() % 8 == 0
            )
        )
    )


class ExactNorm:
    """Compile once and check measured values before capturing a signature."""

    def __init__(self, *, rotate=False):
        if (torch.__version__.split("+")[0], torch.cuda.get_device_capability()) != (
            "2.7.1",
            (9, 0),
        ):
            raise RuntimeError("Experimental kernel requires torch 2.7.1 and SM90")
        self.kernel, self.rotation, self.modulation = compile_kernel()
        self.rotate = rotate
        self.verified = set()
        self.counts = Counter()
        self.strict = True

    def launch(self, x, weight, eps):
        out = torch.empty_like(x)
        status = self.kernel(
            out.data_ptr(),
            x.data_ptr(),
            weight.data_ptr() if weight is not None else None,
            x.size(1),
            x.size(2),
            eps,
            torch.cuda.current_stream(x.device).cuda_stream,
        )
        if status:
            raise RuntimeError(f"rms kernel launch failed, CUDA status {status}")
        return out

    def apply(self, input, normalized_shape, weight=None, eps=None):
        x = input
        eligible = supported(x, normalized_shape, weight, eps)
        key = (tuple(x.shape), weight is not None, eps)
        self.counts[(key, eligible)] += 1
        if not eligible:
            return reference(x, normalized_shape, weight, eps)
        if self.strict and key not in self.verified:
            raise RuntimeError(f"Unverified RMSNorm shape {key}")
        result = self.launch(x, weight, eps)
        if key not in self.verified:
            baseline = reference(x, normalized_shape, weight, eps)
            if not torch.equal(result, baseline):
                raise ArithmeticError(
                    f"RMSNorm rounding mismatch {key}, changed {int(torch.count_nonzero(result != baseline))} values"
                )
            self.verified.add(key)
        return result

    def rotary(self, x, pe, style):
        a, b = pe
        key = (
            "rope",
            tuple(x.shape),
            tuple(a.shape),
            tuple(a.stride()),
            str(style),
            str(a.dtype),
        )
        enabled = (
            style.value == "split"
            and x.is_cuda
            and x.is_contiguous()
            and x.ndim == 3
            and a.ndim == 4
            and x.shape[0] == a.shape[0] == 1
            and x.shape[1] == a.shape[2]
            and x.shape[2] == 2 * a.shape[1] * a.shape[3]
            and a.shape == b.shape
            and a.stride() == b.stride()
            and a.stride(-1) == 1
            and a.device == b.device == x.device
            and a.dtype == b.dtype == x.dtype == torch.bfloat16
            and 0 < x.numel() <= MAX_VIDEO_ROWS * 4096
            and sum((n - 1) * s for n, s in zip(a.shape, a.stride(), strict=True))
            < 2**31
            and all(0 < s <= 4096 * 4096 for s in a.stride()[1:3])
        )
        self.counts[(key, enabled)] += 1
        if not enabled:
            return self.reference_rotate(x, pe, style)
        if self.strict and key not in self.verified:
            raise RuntimeError(f"Unverified rotation signature {key}")
        out = torch.empty_like(x)
        status = self.rotation(
            out.data_ptr(),
            x.data_ptr(),
            a.data_ptr(),
            b.data_ptr(),
            x.numel() // 2,
            a.size(1),
            a.size(3),
            a.stride(1),
            a.stride(2),
            torch.cuda.current_stream(x.device).cuda_stream,
        )
        if status:
            raise RuntimeError(f"RoPE launch failed, CUDA status {status}")
        if key not in self.verified:
            expected = self.reference_rotate(x, pe, style)
            if not torch.equal(expected, out):
                raise ArithmeticError(
                    f"Rotation changed {int(torch.count_nonzero(expected != out))} values for {key}"
                )
            self.verified.add(key)
        return out

    @contextmanager
    def install(self, *, capture):
        if (
            not torch.is_inference_mode_enabled()
            or torch.nn.functional.rms_norm is not reference
        ):
            raise RuntimeError("RMSNorm requires one isolated inference owner")
        self.strict = capture
        with ExitStack() as scope:
            scope.enter_context(
                patch.object(torch.nn.functional, "rms_norm", self.apply)
            )
            if self.rotate:
                from ltx_core.model.transformer import attention

                self.reference_rotate = attention.apply_rotary_emb
                scope.enter_context(
                    patch.object(attention, "apply_rotary_emb", self.rotary)
                )
            yield


def check():
    import fixed as f

    kernel = ExactNorm()
    rng = torch.Generator(device="cuda").manual_seed(9876)
    results = []
    for size in [2048, 4096]:
        for rows in [16, 32, 64, 96, 384, 768, 1024, 1920, 2304]:
            for scale in [1.0, 1e-4, 100.0]:
                x = (
                    scale * torch.randn(1, rows, size, device="cuda", generator=rng)
                ).bfloat16()
                for w in [
                    None,
                    torch.randn(size, device="cuda", generator=rng).bfloat16(),
                ]:
                    assert supported(x, (size,), w, 1.0e-6)
                    y = kernel.launch(x, w, 1.0e-6)
                    a = reference(x, (size,), w, 1.0e-6)
                    diff = int((a != y).count_nonzero())
                    results.append(
                        {
                            "width": size,
                            "rows": rows,
                            "scale": scale,
                            "weighted": w is not None,
                            "changed": diff,
                        }
                    )
    f.write("values.json", {"checks": results})
    print("checks", len(results), "changed", sum(r["changed"] for r in results))
    if any(r["changed"] for r in results):
        raise ArithmeticError("BF16 mismatch detected")
    f.write("complete.json", {"checks": len(results)})


if __name__ == "__main__":
    with torch.inference_mode():
        check()
