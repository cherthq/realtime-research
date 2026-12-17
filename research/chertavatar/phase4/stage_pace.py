"""Paired pacing with the same sealed synthetic prefix in two memory tiers."""

import argparse
import sys
from functools import partial

import fixed as f

from . import prefix_pace
from .bounce import Bounded, Transfer
from .bounce_trial import capture
from .first_call import usage
from .midpoints import allocate
from .overlap_pages import tune
from .paging import install


class StorageTrial(prefix_pace.Trial):
    policies = dict.fromkeys(("pinned7", "bounded7"), "joint7")
    transfer = None
    scan = None

    def __init__(self, args):
        super().__init__(args)
        self.tables = {}

    def prime(self, b, engine):
        hot = super().prime(b, engine)
        self.pager = install(engine, Bounded)
        (pinned, a), pin_ms = f.timed(capture, hot, True)
        (bounded, z), slab_ms = f.timed(capture, hot, False)
        if a[1:] != z[1:] or bounded.prime_ms != pinned.prime_ms:
            raise RuntimeError("Mismatched silent-state banks")
        self.tables.update(pinned7=pinned, bounded7=bounded)
        live = usage(hot)["resident"]
        kept = max(usage(t)["resident"] for t in self.tables.values())
        before = allocate()
        del hot
        freed = before - allocate()
        if freed < 0.98 * (live - kept):
            raise RuntimeError("Retained the device cache")
        self.transfer = Transfer()
        f.write(
            "offload.json",
            {
                "resident": live,
                "kept": kept,
                "freed": freed,
                "payload": z[2],
                "pinned_ms": pin_ms,
                "ordinary_ms": slab_ms,
                "locked": sum(x.nbytes for x, _ in self.transfer.buffers),
                "pinned": all(x.is_pinned() for x, _ in self.transfer.buffers),
            },
        )
        return pinned

    def build(self, b):
        configs = super().build(b)
        for label, table in self.tables.items():
            configs[label] = (configs[label][0], partial(table.bind, lazy=True))
        return configs

    def tune(self, label, runner):
        if self.scan is not None:
            from .heap_trial import compare_heap

            compare_heap(runner.worker, self.scan == "frozen")
        self.pager.clear()
        bounded = label == "bounded7"
        self.pager.transfer = self.transfer if bounded else None
        super().tune(label, runner)
        if label not in self.tables:
            return
        tune(self.tables[label], runner, True)
        prior = runner.service_sample
        start = self.transfer.bytes
        logged = False

        def consume(parts, seconds):
            from .encoded import Cached

            nonlocal logged
            value = prior(parts, seconds)
            if not logged and not isinstance(parts[0], Cached):
                logged = True
                runner._log(
                    "stage_bytes", bounded=bounded, moved=self.transfer.bytes - start
                )
            return value

        runner.service_sample = consume


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--collection", choices=("regular", "frozen"))
    known, rest = parser.parse_known_args()
    sys.argv[1:] = rest
    owner = []

    def trial(options):
        item = StorageTrial(options)
        item.scan = known.collection
        owner.append(item)
        return item

    try:
        prefix_pace.main(trial)
    finally:
        for item in owner:
            if item.transfer is not None:
                item.transfer.close()


if __name__ == "__main__":
    main()
