"""Measure pageable choices using the exact same warmed checkpoint graphs."""

import copy
import gc
import random
from dataclasses import replace

import fixed as f
import torch

from . import first_call as trial
from .paging import EarlyPage, Page, Pager, install, parts, pinned
from .prefix import BOOT, FS, HALF, PAIRS, Opening

MODES = ("hot", "demand", "ahead")


def offload(table, allocate=pinned):
    g = table.engine
    memory = g.workspace
    if not isinstance(memory, Pager):
        raise TypeError("Missing graph pager")
    target = list(parts(g.branches[1].cache, g.branches[1].kv))
    dest = copy.copy(table)
    dest.data = {}
    for pos, slot in table.data.items():
        poses = []
        for v in slot.poses:
            if v.session is not None or v.pcm.any():
                raise ValueError("Only prime with synthetic silence")
            if len(v.pcm):
                if v.position == BOOT + HALF:
                    page = EarlyPage(memory, v.cache, v.kv, allocate)
                else:
                    page = Page(memory, v.cache, v.kv, target, allocate)
                v = replace(v, cache=page, kv=page)
            poses.append(v)
        dest.data[pos] = replace(slot, poses=tuple(poses))
    return dest


def allocate():
    torch.cuda.synchronize()
    gc.collect()
    return torch.cuda.memory_allocated()


def measure(b, g, who, source):
    f.session(b, who, 12029)
    hot, prime = f.timed(Opening, b, g, who)
    pager = g.workspace if isinstance(g.workspace, Pager) else install(g)
    trial.guard(hot)
    paged, cost = f.timed(offload, hot)
    pages = [p.cache for v in paged.data.values() for p in v.poses if len(p.pcm)]
    if len(pages) != PAIRS:
        raise ValueError("Expected every interior branch")
    info = {
        "key": who,
        "resident": trial.usage(hot)["resident"],
        "kept": trial.usage(paged)["resident"],
        "prime": prime,
        "pack": cost,
        "pinned": sum(p.nbytes for p in pages),
        "pages": len(pages),
        "eager_bytes": pages[0].nbytes,
        "tensors": len(pager.destinations),
    }
    trial.guard(paged)
    order = list(range(25, 26 + 32 * PAIRS, 16))
    rng = random.Random(7091)
    rng.shuffle(order)
    expected = {}
    for tick in order:
        end = tick * FS
        interior = (end - BOOT) % (2 * HALF) != 0
        results = []
        for mode in rng.sample(MODES, len(MODES)):
            ms = 0.0
            loads, hits = pager.loads, pager.prefetched

            def earlier(bank, here, enabled=mode == "ahead" and interior):
                nonlocal ms
                if enabled:
                    page = bank.base.saved[here].cache
                    _, ms = f.timed(pager.stage, page)

            checks, row = trial.branch(
                hot if mode == "hot" else paged, mode, end, source, stage=earlier
            )
            delta = pager.loads - loads
            used = pager.prefetched - hits
            if (
                delta != (interior and mode != "hot")
                or used != (interior and mode == "ahead")
                or pager.staged is not None
            ):
                raise ValueError("Transfer accounting mismatch")
            results.append((checks, dict(row, stage=ms, copies=delta, hit=used)))
            if mode == "hot":
                expected[tick] = checks
        for checks, row in results:
            if checks != expected[tick]:
                raise ValueError("PCM, coded opening, pixels or state changed")
            f.append("moves.jsonl", dict(row, key=who, exact=True))
        print(who, tick, f.check_temp(), flush=True)
    before = allocate()
    del hot
    info["freed"] = before - allocate()
    if info["freed"] < 0.98 * (info["resident"] - info["kept"]):
        raise ValueError("A live object retained a CUDA midpoint")
    # Restore after deleting all original states. Stage another page, then
    # overwrite the workspace with a normal front, then restore the old page.
    pager.stage(pages[-1])
    for tick in (57, 41):
        saved, _ = trial.branch(paged, "demand", tick * FS, source)
        if pager.staged is not None or saved != expected[tick]:
            raise ValueError("Stale page after a front or eviction")
    f.append("allocated.jsonl", dict(info, post_evict=True))


if __name__ == "__main__":
    trial.main(measure, MODES)
