"""Replay late quiet cue counterfactuals from matching history.

The bit at position i controls an otherwise permitted read at opportunity i.
The ordinary detector always runs on the received 23 ticks, with no extra
right context. These are offline causal interventions on previous rollouts.
"""

import json
import random
import time

import numpy as np

SOURCES = {"switches": "rollgate", "switches2": "guardseed"}
BLOCKS = (5, 15, 20)
AT = tuple(32 * i + 16 for i in BLOCKS)
SIDE = ("fixed", "hold28")


def prefix(i):
    if not 0 <= i < 24:
        raise ValueError("Unknown event range")
    return (1 << sum(i >= t for t in BLOCKS)) - 1


def route(i, branch):
    current = prefix(i)
    if not 0 <= branch <= current:
        raise ValueError("Setting reads an event that has not happened")
    parent = branch & (prefix(i - 1) if i else 0)
    return parent, branch != parent


def walk(b, h, r, source, who, cues, execute, before):
    import fixed as f

    from phase3 import thermal

    references = {}
    with (f.ROOT.parent / source / "blocks.jsonl").open() as file:
        for line in file:
            row = json.loads(line)
            if row["portrait"] == who and row["method"] in SIDE:
                references[row["i"], row["method"]] = row

    rng = random.Random(3236)
    history = {0: r.cursor}
    count = 0
    for i in range(24):
        active = prefix(i)
        new = {}
        order = list(range(active + 1))
        rng.shuffle(order)
        halves = {}
        for branch in order:
            start = time.monotonic()
            parent, on = route(i, branch)
            mode = SIDE[int(on)]
            beginning = history[parent]
            prior = cues.apply[mode]
            rgb, record = execute(i, mode, states={mode: beginning})
            if cues.apply[mode] - prior != int(on):
                raise ValueError("Treatment did not fire exactly once")
            base = references[i, "fixed"]
            if base["noise"] != record["noise"] or not f.exact(h[4], b.sink):
                raise ValueError("Unmatched stochastic state or reference")
            if branch in (0, active):
                ref = references[i, SIDE[int(branch != 0)]]
                if any(record[k] != ref[k] for k in ("sha", "latent", "sound")):
                    raise ValueError("Failed to reconstruct prior output")
            new[branch] = r.cursor
            front = f.hasharr(rgb[:16])
            if halves.setdefault(parent, front) != front:
                raise ValueError("Future cue changed an earlier half")
            np.save(f.ROOT / f"{who}-{branch}-{i}.npy", rgb, allow_pickle=False)
            f.append(
                "blocks.jsonl",
                {
                    "portrait": who,
                    "method": branch,
                    "i": i,
                    "parent": parent,
                    "active": on,
                    "first": front,
                    **record,
                },
            )
            count += 1
            time.sleep(max(0, 1.10 - (time.monotonic() - start)))
        if len(halves) != len(history):
            raise ValueError("Missing fork")
        history = new
        if i in (*BLOCKS, 23):
            print(who, i, count, f.check_temp(), flush=True)
            thermal.verify(before, thermal.sample())
    return count
