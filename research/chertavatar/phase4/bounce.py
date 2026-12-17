"""Two fixed transfer buffers for an immutable, pageable silent bank.

One serialized CUDA owner. The buffer pool outlives the last device event.
The caller still owns eligibility, cancellation and checkpoint lifetime.
"""

from concurrent.futures import ThreadPoolExecutor

import torch

from .paging import EarlyPage, Pager, eager_copy

WINDOW = 48 << 20
SLOTS = 2
LANES = 6


def segments(entries, capacity=WINDOW):
    """Group by backing store. Only accept dense, independent slab fields."""
    groups = {}
    for target, value in entries:
        source = value.untyped_storage()
        if (
            value.device.type != "cpu"
            or source.nbytes() != capacity
            or target.dtype != value.dtype
            or target.shape != value.shape
            or value.nbytes == 0
            or 1
            + sum((d - 1) * s for d, s in zip(value.shape, value.stride(), strict=True))
            != value.numel()
        ):
            raise ValueError("Expected a dense CPU slab field and matching destination")
        bucket = groups.setdefault(source.data_ptr(), [])
        here = value.storage_offset() * value.element_size()
        bucket.append((here, target, value))
    if not groups:
        raise ValueError("Missing history fields")
    for bucket in groups.values():
        bucket.sort(key=lambda item: item[0])
        first = bucket[0][0]
        end = first
        for here, _, value in bucket:
            if here < end or here % 256:
                raise ValueError("Overlapping or unaligned history")
            end = here + value.nbytes
        if end > capacity:
            raise ValueError("Field outside reserved block")
        ref = bucket[0][2]
        raw = ref.as_strided((capacity // ref.element_size(),), (1,), 0)
        yield first, raw.view(torch.uint8)[first:end], bucket


def issue(first, buffer, targets):
    for offset, dst, sample in targets:
        flat = buffer.narrow(0, offset - first, sample.nbytes).view(sample.dtype)
        view = flat.as_strided(sample.shape, sample.stride())
        dst.copy_(view, non_blocking=True)


@torch.inference_mode()
def fill(dst, src):
    dst.copy_(src)


class Transfer:
    """The next CPU write waits for the last DMA on that particular buffer."""

    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=LANES)
        self.buffers = [
            (
                torch.empty(WINDOW, dtype=torch.uint8, pin_memory=True),
                torch.cuda.Event(),
            )
            for _ in range(SLOTS)
        ]
        self.bytes = self.blocks = 0

    def send(self, entries):
        for index, (first, source, batch) in enumerate(segments(entries)):
            staging, free = self.buffers[index % SLOTS]
            free.synchronize()
            n = len(source)
            view = staging[:n]
            # Split the large pageable copy. The renderer alone enqueues CUDA work.
            list(self.executor.map(fill, view.chunk(LANES), source.chunk(LANES)))
            try:
                issue(first, view, batch)
            finally:
                free.record()
            self.bytes += n
            self.blocks += 1

    def close(self):
        for _, event in self.buffers:
            event.synchronize()
        self.executor.shutdown(wait=True)


class Bounded(Pager):
    transfer = None

    def stage(self, page):
        if self.transfer is None:
            return super().stage(page)
        if page.owner is not self or self.destinations is None:
            raise ValueError("Foreign checkpoint")
        self.clear()
        if isinstance(page, EarlyPage):
            entries = []

            def plan(tensor):
                dst = torch.empty_like(tensor, device=page.device)
                entries.append((dst, tensor))
                return dst

            early, _ = eager_copy(*page.host, plan)
            self.transfer.send(entries)
            self.early = early
        else:
            self.transfer.send(zip(self.destinations, page.host, strict=True))
        self.loads += 1
        self.staged = page
