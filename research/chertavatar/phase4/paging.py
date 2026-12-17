"""Read-only host storage for the five optional silent midpoints.

One serialized CUDA owner. A page lives only in the rehearsal model, is
only made from ownerless templates, and never carries a caller's state.
Load directly into the existing back-graph inputs. All ordinary writes
invalidate the transfer, even if a different caller uses the same graph.
"""

import copy

import torch

from phase3.shared import layout
from phase3.workspace import Workspace


def parts(cache, kv):
    """Enumerate tensors in the same two structures as graphs.snapshot/bank."""
    if not cache.populated or hasattr(cache, "projections"):
        raise ValueError("Expected a populated unprojected cross-history")
    for path, bank in (("current", kv), ("earlier", cache.video_bank)):
        for index, tensors in sorted(bank.items()):
            for j, tensor in enumerate(tensors):
                yield (path, index, j), tensor
    for i, block in enumerate(cache.block_caches):
        for field, value in sorted(vars(block).items()):
            if value is None:
                continue
            values = value if isinstance(value, tuple) else (value,)
            for j, tensor in enumerate(values):
                if not isinstance(tensor, torch.Tensor):
                    raise TypeError("Unsupported history feature")
                yield (field, i, j), tensor


def pairs(target, source):
    """Deduplicate identical position views. Reject conflicting writes."""
    seen = {}
    for (dst_key, dst), (src_key, src) in zip(target, source, strict=True):
        if (
            dst_key != src_key
            or dst.shape != src.shape
            or dst.dtype != src.dtype
            or dst.device != src.device
        ):
            raise ValueError("Changed history layout")
        address = layout(dst)
        if address in seen:
            if seen[address] != layout(src):
                raise ValueError("Captured tensor no longer shares a source")
            continue
        seen[address] = layout(src)
        yield dst, src


def eager_copy(cache, prefix, move):
    """The first short-history branch runs eagerly. Mirror its actual layout."""
    if (
        not cache.populated
        or hasattr(cache, "video_bank")
        or hasattr(cache, "projections")
    ):
        raise ValueError("Expected a shorter, unprojected first block")
    result = type(cache)()
    memo = {}

    def apply(x):
        if x is None:
            return None
        if isinstance(x, tuple):
            return tuple(apply(t) for t in x)
        if not isinstance(x, torch.Tensor):
            raise TypeError("Unexpected eager field")
        k = layout(x)
        if k not in memo:
            memo[k] = move(x)
        return memo[k]

    result.block_caches = []
    for b in cache.block_caches:
        target = copy.copy(b)
        for name, value in vars(b).items():
            setattr(target, name, apply(value))
        result.block_caches.append(target)
    result.populated = True
    values = {k: apply(v) for k, v in prefix.items()}
    return (result, values), sum(x.nbytes for x in memo.values())


def pinned(t):
    return torch.empty_like(t, device="cpu", pin_memory=True)


class EarlyPage:
    """No fixed shape exists yet. Recreate this one on first speech only."""

    def __init__(self, owner, cache, prefix, allocate=pinned):
        self.owner = owner
        self.device = prefix[0, 0][0].device

        def copy_out(t):
            if not t.is_cuda or t.device != self.device:
                raise ValueError("Unexpected short history device")
            x = allocate(t)
            x.copy_(t, non_blocking=True)
            return x

        self.host, self.nbytes = eager_copy(cache, prefix, copy_out)
        torch.cuda.current_stream().synchronize()

    def unpack(self, engine, prefix):
        memory = self.owner
        if engine.workspace is not memory or prefix is not self:
            raise ValueError("Foreign eager page")
        if memory.staged is self:
            memory.prefetched += 1
        else:
            memory.stage(self)
        restored = memory.early
        memory.clear()
        return restored


class Page:
    """Metadata for the captured graph. No eager indexing is allowed."""

    populated = True

    def __init__(self, owner, cache, kv, target, allocate=pinned):
        self.owner = owner
        self.length = len(kv)
        self.held_tokens = kv[0, 0][0].shape[1]
        self.host = []
        destinations = []
        for dst, src in pairs(target, parts(cache, kv)):
            if not dst.is_cuda:
                raise ValueError("Only CUDA graph inputs may be paged")
            destinations.append(dst)
            x = allocate(dst)
            self.host.append(x)
            x.copy_(src, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        owner.set_targets(destinations)

    def __len__(self):
        return self.length

    @property
    def nbytes(self):
        return sum(x.nbytes for x in self.host)


class Pager(Workspace):
    def __init__(self):
        self.destinations = None
        self.loads = self.prefetched = 0
        super().__init__()

    def set_targets(self, destinations):
        if self.destinations is None and destinations:
            self.destinations = tuple(destinations)
        elif not destinations or any(
            a is not b for a, b in zip(self.destinations, destinations, strict=True)
        ):
            raise ValueError("Expected the same back graph")

    def clear(self):
        self.staged = None
        self.early = None
        super().clear()

    def stage(self, page):
        if page.owner is not self or self.destinations is None:
            raise ValueError("Foreign midpoint")
        self.clear()
        if isinstance(page, EarlyPage):
            self.early, _ = eager_copy(
                *page.host, lambda x: x.to(page.device, non_blocking=True)
            )
        else:
            for dst, src in zip(self.destinations, page.host, strict=True):
                dst.copy_(src, non_blocking=True)
        self.loads += 1
        self.staged = page

    def acquire(self, cache, prefix):
        if not (isinstance(cache, Page) or isinstance(prefix, Page)):
            return super().acquire(cache, prefix)
        if cache is not prefix or cache.owner is not self:
            raise ValueError("Mismatched history")
        if self.staged is prefix:
            self.prefetched += 1
        else:
            self.stage(prefix)
        # Even a read is single use. Never assume a captured graph retains
        # writable intermediates for an additional inference.
        self.staged = None
        return True


def install(engine, pager=Pager):
    if (
        type(engine.workspace) is not Workspace
        or not engine.shared
        or engine.window != 16
        or not engine.eligible
        or engine.priming
        or engine.selective is None
        or engine.branches[0].cache is not engine.branches[1].cache
        or engine.branches[0].out is not engine.branches[1].kv
    ):
        raise ValueError("Expected the frozen single-owner 16+16 graphs")
    engine.workspace = pager()
    return engine.workspace
