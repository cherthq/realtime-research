"""Compare prefetch from pageable slabs, with and without a small staging area."""

import random
import time

import fixed as f

from . import first_call as trial
from .bounce import SLOTS, WINDOW, Bounded, Transfer
from .midpoints import offload
from .paging import install
from .prefix import FS, Opening
from .sealed import seal
from .slabs import COUNT, SIZE, Slabs

MODES = ("pinned", "ordinary", "bounded")
HOST_COUNT = 280


def capture(hot, pinned):
    pool = Slabs() if pinned else Slabs(HOST_COUNT, WINDOW, pin=False)
    if any(x.is_pinned() != pinned for x in pool.host):
        raise ValueError("Unexpected storage type")
    bank = seal(offload(hot, pool))
    return bank, (sum(v > 0 for v in pool.occupied), pool.fields, pool.payload)


def measure(b, g, who, source):
    f.session(b, who, 12029)
    pager = g.workspace if isinstance(g.workspace, Bounded) else install(g, Bounded)
    pager.clear()
    hot, prime = f.timed(Opening, b, g, who)
    (ordinary, dimensions), make = f.timed(capture, hot, False)
    (pinned, reference), control = f.timed(capture, hot, True)
    if dimensions[1:] != reference[1:]:
        raise ValueError("Unequal tensors in storage")
    transfer, alloc = f.timed(Transfer)
    try:
        for table in (ordinary, pinned):
            trial.guard(table, "sealed")
        f.append(
            "storage.jsonl",
            {
                "key": who,
                "prime": prime,
                "ordinary": make,
                "pinned": control,
                "alloc": alloc,
                "locked": SLOTS * WINDOW,
                "fully": COUNT * SIZE,
                "fields": dimensions[1],
                "payload": dimensions[2],
                "backing": dimensions[0] * WINDOW,
                "size": sum(s.nbytes for s, _ in transfer.buffers),
                "actual_pinned": all(s.is_pinned() for s, _ in transfer.buffers),
            },
        )
        ticks = list(range(41, 170, 32))
        rng = random.Random(12739)
        rng.shuffle(ticks)
        # Finish resident checks first. Holding this 12 GiB reference
        # while repeatedly rebuilding eager pages can exhaust the allocator.
        reference_checks = {}
        for tick in ticks:
            pager.clear()
            reference_checks[tick], _ = trial.branch(hot, "hot", tick * FS, source)
            time.sleep(0.65)
        import torch

        del hot
        pager.clear()
        torch.cuda.empty_cache()
        for tick in ticks:
            gold = reference_checks[tick]
            order = list(MODES)
            rng.shuffle(order)
            for turn in range(len(order)):
                for rank, label in enumerate(order[turn:] + order[:turn]):
                    t = time.monotonic()
                    pager.clear()
                    pager.transfer = transfer if label == "bounded" else None
                    used, fetched = pager.loads, pager.prefetched
                    start, blocks = transfer.bytes, transfer.blocks
                    elapsed = None

                    def stage(reader, edge):
                        nonlocal elapsed
                        page = reader.base.saved[edge].cache
                        _, elapsed = f.timed(pager.stage, page)

                    proof, row = trial.branch(
                        pinned if label == "pinned" else ordinary,
                        "sealed",
                        tick * FS,
                        source,
                        stage=stage,
                    )
                    if (
                        proof != gold
                        or elapsed is None
                        or pager.staged is not None
                        or pager.loads != used + 1
                        or pager.prefetched != fetched + 1
                    ):
                        raise ValueError("Incorrect staged continuation")
                    f.append(
                        "restores.jsonl",
                        dict(
                            **row,
                            key=who,
                            path=label,
                            turn=turn,
                            rank=rank,
                            stage=elapsed,
                            blocks=transfer.blocks - blocks,
                            moved=transfer.bytes - start,
                            exact=True,
                        ),
                    )
                    time.sleep(max(0.0, 1.35 - (time.monotonic() - t)))
            print(who, tick, f.check_temp(), flush=True)
        # A wrong prefetch followed by a real front may not leak stale audio.
        pager.transfer = transfer
        pager.stage(ordinary.data[(169 - 16) * FS].poses[0].cache)
        test, _ = trial.branch(ordinary, "sealed", 57 * FS, source)
        pager.transfer = None
        check, _ = trial.branch(pinned, "sealed", 57 * FS, source)
        if test != check or pager.staged is not None:
            raise ValueError("Checkpoint survived overwrite")
    finally:
        pager.clear()
        pager.transfer = None
        transfer.close()


if __name__ == "__main__":
    trial.main(measure, MODES, repeats=3)
