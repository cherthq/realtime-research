"""Prove that each silent fork and the unsplit fallback survive another writer."""

import argparse
import time
from itertools import count
from pathlib import Path

import fixed as f
import numpy as np
import torch
from inputs import cases, digest
from phase1_sweep import pcm, shifted
from realtime.contracts import AudioChunk
from research.chertavatar.phase2.stream import Edge, Request

from phase3 import thermal
from phase3.graphs import streaming, streaming_options
from phase3.runtime import MODES, factory

from .first_call import signature
from .prefix import FS, HALF, quiet
from .rebase import Cursor
from .rebase_state import Remember


def run(b, engine, who, recording, where):
    bank = Remember(factory(b, engine, MODES["joint7"], portrait=who), b, object(), 7)
    order = count(20)
    initial = Edge(0, 0)
    eager = engine.eager
    for token in (1, 2, 4):
        before = initial
        silent, req = quiet(bank.session, before, token)
        idle = bank.render(silent, req)
        initial = req.children[-1]
        # Tick zero runs f.gen before a graph renderer exists. At 25
        # the worker lacks one history group, so the first pair uses
        # two eager evaluations. The second pair and retries are graphed.
        if engine.eager != eager + (0 if token == 1 else 2):
            raise ValueError(
                f"Unexpected startup or silent fallback at {token}, eager={engine.eager - eager}"
            )
    required = req.children[where]
    position = required.position - HALF // 2
    fork = Cursor(next(order), position, position, required)
    prefix = idle[where].frames[:8]
    fixed = f.hasharr(prefix)
    d = shifted(recording, 0)
    source = pcm(d)[(d["offset"] + d["restart"]) * FS :][: 39 * FS]
    if len(source) != 39 * FS or not np.any(source[:HALF]):
        raise ValueError("Expected speech at the recorded restart")

    def branch(start):
        here = start
        result = []
        cost = []
        for j in (0, HALF):
            a = AudioChunk(
                "voice",
                2,
                here.position,
                source[j : j + HALF],
                HALF,
                source[j + HALF : j + HALF + 7 * FS],
            )
            child = Edge(next(order), here.position + HALF)
            hold = tuple(dict.fromkeys((fork, required, here)))
            query = Request(bank.session, here, (child,), hold, listening_cues=True)
            (packet,), ms = f.timed(bank.render, a, query)
            if packet.audio is not a or packet.frames.shape != (16, 384, 512, 3):
                raise ValueError("Unexpected output or changed audio")
            cost.append(ms)
            result.append(packet.frames)
            here = child
        y = np.concatenate(result)
        return (signature(bank.bank.saved[here]), f.hasharr(y)), cost, y

    replays = engine.replays
    saved = signature(bank.bank.saved[required])
    a, ms, y = branch(fork)
    left = signature(bank.bank.saved[fork])
    x, old, z = branch(required)
    time.sleep(0.5)
    replay, ms2, _ = branch(fork)
    old_again, old2, _ = branch(required)
    if not (
        fixed == f.hasharr(prefix)
        and saved == signature(bank.bank.saved[required])
        and left == signature(bank.bank.saved[fork])
        and replay == a
        and x == old_again
        and a != x
    ):
        raise ValueError("A state, speech continuation or original frame changed")
    if engine.replays - replays != 16 or engine.eager != eager + 2:
        raise ValueError("Expected 4 branches x 2 packets x 2 graph steps")
    f.append(
        "forks.jsonl",
        {
            "key": who,
            "recording": recording["key"],
            "tick": (fork.position - before.position) // FS,
            "source": f.hasharr(source),
            "commit": fixed,
            "speech": a[1],
            "previous": x[1],
            "first": ms,
            "second": ms2,
            "base": old,
            "base_again": old2,
            "verified": True,
            "change": float(np.mean(abs(y[0].astype(float) - prefix[-1]))),
            "prior": float(np.mean(abs(z[0].astype(float) - idle[where].frames[-1]))),
        },
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    streaming_options(parser)
    options = parser.parse_args()
    names = ("call02", "call07")
    f.write(
        "protocol.json",
        dict(
            **vars(options),
            portraits=names,
            seed=12029,
            sources={i.name: digest(i) for i in Path(__file__).parent.glob("*.py")},
        ),
    )
    b = f.start()
    with f.sampler(b, 2):
        f.fresh(b, names[0], 12029)
        engine = streaming(options)
        engine.prime(b)
        start = thermal.sample()
        n = 0
        for who in names:
            f.session(b, who, 12029)
            for case in cases()[::2]:
                for where in (0, 1):
                    run(b, engine, who, case, where)
                    n += 1
                    print(n, who, where, f.check_temp(), flush=True)
                    time.sleep(1.5)
    if n != 16 or engine.eager != 2 * n or engine.replays < 16 * n:
        raise ValueError(
            f"Incomplete or non-graph check {n=} eager={engine.eager}, replays={engine.replays}"
        )
    f.write(
        "complete.json",
        dict(
            rows=n, thermal_us=thermal.verify(start, thermal.sample()), **engine.stats()
        ),
    )


if __name__ == "__main__":
    main()
