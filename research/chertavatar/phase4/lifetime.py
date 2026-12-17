"""Paired prefix service measurements with one fully charged build per reference."""

import gc
import hashlib
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

import fixed as f
import numpy as np
import torch

from . import first_call as trial
from .midpoints import offload
from .paging import Pager, install
from .prefix import FS, Opening
from .sealed import seal

METHODS = ("direct", "sealed")
ROUNDS = 8
# Fixed stress mix. Separate the shorter 8 from the 24 longer openings.
TICKS = [*range(25, 153, 16), *([153] * 4), *([169] * 3), *([185] * 17)]


def build(b, g, who, pooled=False):
    details = {}
    host = ()
    if pooled:
        from .slabs import prepare

        with ThreadPoolExecutor(max_workers=1) as allocator:
            started = time.perf_counter()
            future = allocator.submit(prepare)
            raw, denoise = f.timed(Opening, b, g, who)
            pool, mapping = future.result()
            joined = 1000 * (time.perf_counter() - started)
        details.update(mapping=mapping, joined=joined)
        host = (pool,)
    else:
        raw, denoise = f.timed(Opening, b, g, who)
    if not isinstance(g.workspace, Pager):
        install(g)
    pages, transfer = f.timed(offload, raw, *host)
    del raw
    gc.collect()
    bank, freeze = f.timed(seal, pages)
    if pooled:
        details.update(
            fields=pool.fields,
            slabs=sum(k > 0 for k in pool.occupied),
            reserved=pool.size * len(pool.host),
            payload=pool.payload,
        )
    return bank, denoise, transfer, freeze, details


def read(bank, mode, tick):
    checks = []
    reader, _, _, data, steps = trial.produce(bank, mode, tick * FS, checks=checks)
    if mode == "sealed" and reader.base.renderer is not None:
        raise ValueError("Unexpected materialization")
    return data, steps, checks


def measure(bank, mode, tick):
    (data, steps, checks), wall = f.timed(read, bank, mode, tick)
    start = time.perf_counter()
    if not all(np.array_equal(x, y) for x, y in checks):
        raise ValueError("Different pictures in measured prefix")
    audit = 1000 * (time.perf_counter() - start)
    return data, {
        "method": mode,
        "wall": wall,
        "audit": audit,
        "calls": len(steps),
        "render": sum(x["render_ms"] for x in steps),
        "encode": sum(x["encode_ms"] for x in steps),
        "wire": len(data),
    }


def run(b, g, who, source, *, pooled=False):
    f.session(b, who, 12029)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    (bank, prime, move, freeze, details), setup = f.timed(build, b, g, who, pooled)
    threaded = "pinned_num_register_threads:8" in os.environ["PYTORCH_CUDA_ALLOC_CONF"]
    print(who, setup, prime, move, freeze, threaded, details, flush=True)
    trial.guard(bank, mode="sealed")
    witness = hashlib.sha256()
    rng = random.Random(72443)
    for cycle in range(ROUNDS):
        order = [False, True] * (len(TICKS) // 2)
        rng.shuffle(order)
        for i, tick in enumerate(rng.sample(TICKS, len(TICKS))):
            data = None
            pair = []
            for position, mode in enumerate(METHODS[::-1] if order[i] else METHODS):
                wire, row = measure(bank, mode, tick)
                if data is not None and wire != data:
                    raise ValueError("Changed video payload")
                data = wire
                pair.append(
                    dict(
                        key=who,
                        repeat=cycle * len(TICKS) + i,
                        tick=tick,
                        position=position,
                        setup=setup,
                        exact=True,
                        **row,
                    )
                )
            witness.update(data)
            for row in pair:
                f.append("life.jsonl", row)
            time.sleep(0.90)
            if i % 8 == 7:
                print(who, cycle, i, f.check_temp(), flush=True)
    # Separate equivalence audit on all legal continuation points.
    # No audit time is counted as construction or speech-free service.
    for tick in range(25, 186, 16):
        checks = []
        for method in METHODS:
            g.workspace.clear()
            proof, _ = trial.branch(bank, method, tick * FS, source)
            checks.append(proof)
        if checks[0] != checks[1]:
            raise ValueError("Speech continuation changed after repeated use")
        witness.update(b"".join(checks[0]))
        time.sleep(1.0)
    f.append(
        "build.jsonl",
        {
            "key": who,
            "setup": setup,
            "prime": prime,
            "move": move,
            "freeze": freeze,
            "threaded": threaded,
            "witness": witness.hexdigest(),
            "peak": torch.cuda.max_memory_allocated(),
            **details,
        },
    )


if __name__ == "__main__":
    trial.main(run, METHODS, repeats=ROUNDS * len(TICKS))
