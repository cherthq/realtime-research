"""One-process CPython timer, off unless the fixed burst workload asks for it."""

import gc
from contextlib import contextmanager
import os
from pathlib import Path
import time


def resident():
    return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf(
        "SC_PAGE_SIZE"
    )


class Observer:
    def __init__(self, policy, sink):
        if policy not in ("observe", "sweep", "freeze"):
            raise ValueError("Unknown collection policy")
        self.policy = policy
        self.sink = sink
        self.index = None
        self.start = None

    def hook(self, phase, info):
        if self.index is None:
            return
        now = time.perf_counter()
        if phase == "start":
            self.start = now
            return
        if self.start is None:
            self.incomplete = True
            return
        g = info["generation"]
        ms = (now - self.start) * 1000
        self.calls[g] += 1
        self.totals[g] += ms
        if g == 2 or ms >= 0.5:
            self.events.append([g, (self.start - self.zero) * 1000, ms])
        self.start = None

    def open(self, index, zero):
        if self.index is not None or self.start is not None:
            raise RuntimeError("Overlapping trials")
        self.events = []
        self.calls = [0, 0, 0]
        self.totals = [0.0, 0.0, 0.0]
        self.incomplete = False
        self.zero = zero
        self.index = index

    def close(self, active):
        index = self.index
        self.index = None
        if index is None or self.start is not None or self.incomplete:
            raise RuntimeError("Partial collection record")
        rss = resident()
        self.sink(
            "observer.jsonl",
            dict(
                trial=index,
                events=self.events,
                counts=self.calls,
                totals=self.totals,
                rss=rss,
                active=active,
                policy=self.policy,
                enabled=gc.isenabled(),
                locked=gc.get_freeze_count(),
                startup=self.startup,
            ),
        )


@contextmanager
def capture(policy, sink):
    if not gc.isenabled() or gc.get_freeze_count():
        raise RuntimeError("Need ordinary GC in a clean research process")
    observer = Observer(policy, sink)
    original = gc.get_threshold()
    initialized = time.perf_counter()
    if policy != "observe":
        gc.collect(2)
    try:
        if policy == "freeze":
            gc.freeze()
        observer.startup = (time.perf_counter() - initialized) * 1000
        gc.callbacks.append(observer.hook)
        try:
            yield observer
        finally:
            gc.callbacks.remove(observer.hook)
    finally:
        if policy == "freeze":
            gc.unfreeze()
        if (
            not gc.isenabled()
            or original != gc.get_threshold()
            or gc.get_freeze_count()
        ):
            raise RuntimeError("Collection settings changed")
