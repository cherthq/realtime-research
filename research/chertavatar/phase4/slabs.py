"""One finite host pool for the synthetic silent 512 × 384 prefix.

Only the allocation thread pins host memory. The renderer owns all copies,
inference and playback. A view keeps its slab alive. Never rewind or reuse
a range while any checkpoint can refer to it.
"""

import time

import torch

SIZE = 256 << 20
COUNT = 48
ALIGN = 256


class Slabs:
    def __init__(self, count=COUNT, size=SIZE, *, pin=True):
        if count <= 0 or size < ALIGN or size % ALIGN:
            raise ValueError("Slabs require a whole number of cache lines")
        self.occupied = [0] * count
        self.size = size
        self.fields = self.payload = 0
        self.host = [
            torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=pin)
            for _ in range(count)
        ]

    def __call__(self, tensor):
        """Mirror empty_like's dense memory format, including transposes."""
        if tensor.layout != torch.strided or tensor.is_quantized:
            raise ValueError("Expected dense history tensor")
        n = tensor.nbytes
        if not n:
            return torch.empty_like(tensor, device="cpu")
        for i, here in enumerate(self.occupied):
            if here + n <= self.size:
                stride = (
                    tensor.stride()
                    if tensor.is_contiguous()
                    else torch.empty_like(tensor, device="meta").stride()
                )
                flat = self.host[i].narrow(0, here, n).view(tensor.dtype)
                # as_strided applies to the underlying allocation. Never
                # allow its view to reach into the next field.
                if (
                    1
                    + sum(
                        (s - 1) * v for s, v in zip(tensor.shape, stride, strict=True)
                    )
                    != tensor.numel()
                ):
                    raise ValueError("Unexpected nondense field")
                self.occupied[i] = (here + n + ALIGN - 1) // ALIGN * ALIGN
                self.fields += 1
                self.payload += n
                return flat.as_strided(tensor.shape, stride)
        raise MemoryError("Synthetic checkpoint pool exceeded its reservation")


def prepare():
    start = time.perf_counter()
    pool = Slabs()
    return pool, 1000 * (time.perf_counter() - start)


if __name__ == "__main__":
    from functools import partial

    from .lifetime import METHODS, ROUNDS, TICKS, run, trial

    trial.main(partial(run, pooled=True), METHODS, repeats=ROUNDS * len(TICKS))
