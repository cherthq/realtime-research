"""Process-local heap experiment. Never freeze a server while it has callers."""

import asyncio
import gc
import time
import weakref
from contextlib import contextmanager


class Sentinel:
    """A new unreachable cycle must remain collectible during the experiment."""


def make_cycle():
    node = Sentinel()
    node.back = node
    return weakref.ref(node)


@contextmanager
def stationary(enabled):
    """Held only while a dedicated, otherwise idle replay process runs."""
    if gc.get_freeze_count() or not gc.isenabled():
        raise RuntimeError("A fresh interpreter with collection enabled is required")
    a = time.perf_counter()
    gc.collect(2)
    b = time.perf_counter()
    if enabled:
        gc.freeze()
    c = time.perf_counter()
    try:
        state = {
            "collect_ms": (b - a) * 1000,
            "freeze_ms": (c - b) * 1000,
            "objects": gc.get_freeze_count(),
            "automatic": gc.isenabled(),
        }
        yield state
    finally:
        if enabled:
            gc.unfreeze()
        if gc.get_freeze_count() or not gc.isenabled():
            raise RuntimeError("Collection policy not restored")


def arm(clock, cut_ms):
    """Stress after first local onset, or immediately before an interrupt."""
    return clock + (0.250 if cut_ms is None else (cut_ms - 25) / 1000)


async def collision(call, original, rate, trace, matched, cut_ms, save):
    # No polling task or extra media in the control. Both variants issue one
    # full scan at the same target on the decoded-speech timeline.
    deliver = call.deliver
    loop = asyncio.get_running_loop()
    handle = None
    evidence = {}

    def probe(when):
        ref = make_cycle()
        start = time.monotonic()
        collected = gc.collect(2)
        end = time.monotonic()
        evidence.update(
            forced_ms=(end - start) * 1000,
            start_late_ms=(start - when) * 1000,
            cycle_freed=ref() is None,
            collected=collected,
        )

    async def publish(*values):
        nonlocal handle
        await deliver(*values)
        if handle is None and call.first_reply is not None:
            target = arm(call.origin + call.first_reply[0] / rate, cut_ms)
            handle = loop.call_later(max(0, target - time.monotonic()), probe, target)

    call.deliver = publish
    try:
        result = await original(trace, matched, cut_ms, save)
    finally:
        if handle is not None:
            handle.cancel()
        call.deliver = deliver
    if not evidence.get("cycle_freed"):
        raise RuntimeError("Full scan did not run or failed to free a new cycle")
    return {**result, **evidence}
