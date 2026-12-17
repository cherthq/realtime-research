"""Isolate host pauses on the exact deferred 768 renderer in a private process."""

import gc
import time
from contextlib import contextmanager
from unittest.mock import patch

from .combined import Wide
from .heap_policy import make_cycle, stationary

ARMS = ("plainGC", "quietGC")
TEST_SHIFT = 11
TEST_TICK = 64


class Trace:
    def __init__(self, key, shift, arm):
        self.batch = {"key": key, "shift": shift, "method": arm}
        self.readings = []

    def timed(self, render, *args, **kwargs):
        tick = len(self.readings) * 16
        inject = self.batch["shift"] == TEST_SHIFT and tick == TEST_TICK
        elapsed = 0
        major = 0
        count = 0
        begin = None

        def observe(phase, info):
            nonlocal elapsed, major, count, begin
            if phase == "start":
                begin = time.perf_counter_ns()
            elif phase == "stop" and begin is not None:
                elapsed += time.perf_counter_ns() - begin
                count += 1
                major += int(info["generation"] == 2)
                begin = None

        gc.callbacks.append(observe)
        try:
            if inject:
                marker = make_cycle()
                gc.collect(2)
                if marker() is not None or not major:
                    raise RuntimeError("Collection probe missed")
            output = render(*args, **kwargs)
        finally:
            gc.callbacks.remove(observe)
        self.readings.append(
            dict(
                **self.batch,
                tick=tick,
                injected=inject,
                major=major,
                scans=count,
                scan_ms=elapsed / 1e6,
            )
        )
        return output


class Service(Wide):
    def __init__(self):
        super().__init__(False)
        self.methods = ARMS
        self.measure = None

    def stage(self, arm):
        return super().stage("released")

    def configure(self, runner, arm):
        super().configure(runner, arm)
        if self.measure is not None:
            wrap, trace = self.measure
            original = runner.render

            def render(*args, **kwargs):
                return trace.timed(original, *args, **kwargs)

            wrap.enter_context(patch.object(runner, "render", render))

    @contextmanager
    def paired(self, b, d, arm, h, anchor):
        from contextlib import ExitStack

        import fixed as f

        trace = Trace(d["key"], d["shift"], arm)
        try:
            with stationary(arm == "quietGC") as state, ExitStack() as wrap:
                self.measure = wrap, trace
                yield h, anchor
        finally:
            self.measure = None
        f.append("preflight.jsonl", dict(**trace.batch, **state))
        for record in trace.readings:
            f.append("collections.jsonl", record)
