"""Synchronous host transfer probes. GPU metrics never stand in for caller timing.

Use one tensor per lane. A view of its bytes is valid only during a single
transaction. Consumers receive independent numpy storage before releasing it.
No pinned region (nor a reference to it) can escape to an async publisher.
"""

from dataclasses import dataclass

import numpy as np

LAYOUTS = (512, 640, 768)
CASES = ("all", "half", "page", "pageHalf", "locked", "lockedHalf", "own")
ROUNDS = 32
SEED = 7349


def sizes(width):
    if width not in LAYOUTS:
        raise ValueError("Unsupported 4:3 grid")
    return 32, 3 * width // 4, width, 3


@dataclass
class Slab:
    data: object
    start: int
    stop: int

    @classmethod
    def make(cls, width, start, stop, *, locked, paper_grid=False):
        import torch

        if (start, stop) not in ((0, 16), (16, 32), (0, 32)):
            raise ValueError("Unsupported packet interval")
        if paper_grid and width != 768:
            raise ValueError("The published grid is 768 by 512")
        dims = (32, 512, 768, 3) if paper_grid else sizes(width)
        data = torch.zeros(dims, dtype=torch.uint8, device="cpu", pin_memory=locked)
        return cls(data, start, stop)

    def borrow(self, x):
        if (
            x.shape != self.data.shape
            or x.dtype != self.data.dtype
            or not x.is_contiguous()
        ):
            raise ValueError("Unmatched GPU result")
        # copy_ is intentionally synchronous. This thread consumes the result now.
        self.data[self.start : self.stop].copy_(
            x[self.start : self.stop], non_blocking=False
        )
        return self.data.numpy()


def micro():
    import argparse
    import random
    import resource
    import time

    import fixed as f
    import torch

    from phase3 import thermal

    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    before = thermal.sample()
    rng = random.Random(SEED)
    page = resource.getpagesize()
    count = 0
    for width in LAYOUTS:
        shape = sizes(width)
        # Fill both lanes with distinct test bytes. Alternate sample parity.
        gen = torch.Generator(device="cuda").manual_seed(SEED + width)
        sources = [
            torch.randint(256, shape, dtype=torch.uint8, device="cuda", generator=gen)
            for _ in range(2)
        ]
        expected = [x.cpu().numpy() for x in sources]
        slots = {}
        for name in ("page", "locked"):
            for start, stop in ((0, 16), (16, 32), (0, 32)):
                t0 = time.perf_counter()
                slots[name, start, stop] = Slab.make(
                    width, start, stop, locked=name == "locked"
                )
                f.append(
                    "slabs.jsonl",
                    {
                        "width": width,
                        "method": name,
                        "start": start,
                        "end": stop,
                        "ms": 1000 * (time.perf_counter() - t0),
                    },
                )
        for i in range(-2, ROUNDS):
            methods = list(CASES)
            rng.shuffle(methods)
            for method in methods:
                start = 16 * (i % 2)
                stop = start + 16
                j = (i // 2) % 2
                x = sources[j]
                subset = method in ("half", "own", "pageHalf", "lockedHalf")
                physical = stop - start if subset else 32
                region = slice(start, stop)
                stage = None
                if method not in ("all", "half", "own"):
                    name = "locked" if method.startswith("locked") else "page"
                    stage = slots[name, start if subset else 0, stop if subset else 32]
                torch.cuda.synchronize()

                def minor():
                    return resource.getrusage(resource.RUSAGE_SELF).ru_minflt

                a = minor()
                t0 = time.perf_counter()
                if method == "own":
                    # A new numpy object whose sole torch owner is the returned data.
                    data = torch.empty_like(x[region], device="cpu", pin_memory=True)
                    data.copy_(x[region], non_blocking=False)
                    host = data.numpy()
                elif stage is not None:
                    host = stage.borrow(x)[region]
                elif subset:
                    host = x[region].cpu().numpy()
                else:
                    host = x.cpu().numpy()[region]
                t1 = time.perf_counter()
                b = minor()
                result = host if method == "own" else host.copy()
                t2 = time.perf_counter()
                c = minor()
                if not np.array_equal(result, expected[j][region]):
                    raise ValueError("Invalid readback")
                if stage is not None and np.shares_memory(result, stage.data.numpy()):
                    raise ValueError("Borrowed storage escaped the transaction")
                if i >= 0:
                    f.append(
                        "transfer.jsonl",
                        {
                            "width": width,
                            "method": method,
                            "i": i,
                            "start": start,
                            "size": physical * int(np.prod(shape[1:])),
                            "copy_ms": 1000 * (t1 - t0),
                            "out_ms": 1000 * (t2 - t1),
                            "ms": 1000 * (t2 - t0),
                            "minor": b - a,
                            "out_minor": c - b,
                        },
                    )
                    count += 1
                del host, result
                if method == "own":
                    del data
        del slots, expected, sources
        print(width, count, flush=True)
    f.write(
        "complete.json",
        {
            "rows": count,
            "page": page,
            "torch": torch.__version__,
            "thermal_us": thermal.verify(before, thermal.sample()),
        },
    )


if __name__ == "__main__":
    micro()
