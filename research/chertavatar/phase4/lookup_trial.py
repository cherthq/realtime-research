"""The no-copy path must preserve every unplayed fork and all continuation bytes."""

import gc
import random

import fixed as f
import torch

from . import first_call as trial
from .midpoints import offload
from .paging import Pager, install
from .prefix import FS, Opening
from .sealed import seal

MODES = ("demand", "sealed")


def run(b, g, who, source):
    f.session(b, who, 12029)
    gc.collect()
    torch.cuda.empty_cache()
    raw = Opening(b, g, who)
    pager = g.workspace if isinstance(g.workspace, Pager) else install(g)
    pages = offload(raw)
    del raw
    gc.collect()
    bank, build = f.timed(seal, pages)
    trial.guard(bank, mode="sealed")
    trial.guard(bank)
    rng = random.Random(34291)
    # Both readers see exactly the same immutable data. Only one may borrow it.
    for repeat in range(trial.REPETITIONS):
        wire = None
        for method in rng.sample(MODES, len(MODES)):
            reader, _, _, data, steps = trial.produce(bank, method, bank.end)
            if wire is not None and wire != data:
                raise ValueError("Divergent quiet stream")
            if (reader.base.renderer is None) != (method == "sealed"):
                raise ValueError("Wrong deferred restore policy")
            wire = data
            for step in steps:
                f.append(
                    "lookups.jsonl", dict(key=who, repeat=repeat, seal=build, **step)
                )
            del reader

    for tick in rng.sample(range(25, 186, 16), 11):
        expected = None
        for method in rng.sample(MODES, len(MODES)):
            pager.clear()
            copies = pager.loads
            signs, row = trial.branch(bank, method, tick * FS, source)
            if expected is not None and signs != expected:
                raise ValueError(
                    "Rebased cursor, payload, RGB, decoding or PCM changed"
                )
            expected = signs
            f.append(
                "forks.jsonl",
                dict(key=who, copies=pager.loads - copies, exact=True, **row),
            )
        print(who, tick, f.check_temp(), flush=True)


if __name__ == "__main__":
    trial.main(run, MODES)
