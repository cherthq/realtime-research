"""Measure the critical path and total cost of history-only precomputation."""

import random
from pathlib import Path

import fixed as f
import numpy as np
import torch
from inputs import cases, digest
from phase1_sweep import feed, pcm, shifted

from . import RenderAborted
from .bench import native
from .proof import compare, footprint
from .windows import WindowRenderer

FS = f.FS


class Stop:
    """Deterministic cancellation inside a specific denoising evaluation."""

    def __init__(self, n):
        self.left = n

    def is_set(self):
        self.left -= 1
        return self.left == 0


def check(b, h, audio, kind, stop_at):
    f.put(b, h)
    torch.cuda.reset_peak_memory_stats()
    runner = WindowRenderer(b, strict=kind != "working")
    pre = retained = 0
    if kind == "prefetch":
        _, pre = f.timed(runner.prefill, "speaking")
        retained = footprint(runner.cursor)
        compare(h, f.take(b))
    entry = runner.cursor
    left, right = audio[: 23 * FS].copy(), audio[16 * FS : 39 * FS].copy()
    prefix, front = f.timed(runner.render, left, 2, "speaking")
    mid = runner.cursor
    suffix, back = f.timed(runner.render, right, 2, "speaking")
    expected = runner.cursor
    # Check one cancellation in each direction, including hooks on the
    # original module, device RNG and attention state after re-entering.
    if kind in {"working", "prefetch"}:
        for checkpoint, chunk, target in [(entry, left, prefix), (mid, right, suffix)]:
            runner.restore(checkpoint)
            try:
                runner.render(chunk, 2, "speaking", stop=Stop(stop_at))
            except RenderAborted:
                assert runner.cursor is checkpoint
            else:
                raise RuntimeError("Cancellation hook never fired")
            assert np.array_equal(target, runner.render(chunk, 2, "speaking"))
        compare(runner.cursor.state, expected.state)
    return {
        "method": kind,
        "prefill_ms": pre,
        "prefix_ms": front,
        "suffix_ms": back,
        "total_ms": pre + front + back,
        "retained": retained,
        "peak": torch.cuda.max_memory_allocated(),
        "prefix": f.hasharr(prefix),
        "suffix": f.hasharr(suffix),
        "noise": f.hasharr(expected.state[2]),
        "abort_at": stop_at if kind != "inline" else None,
    }


@torch.inference_mode()
def main():
    rng = random.Random(1512)
    f.write(
        "protocol.json",
        {"sources": {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")}},
    )
    b = f.start()
    count = 0
    with f.sampler(b, 2):
        for i, row in enumerate(cases()):
            d = shifted(row, 0)
            raw = pcm(d)
            f.fresh(b, d["who"], d["seed"])
            cursor = 0
            for context, t in (("quiet", 0), ("pause", d["block"])):
                while cursor < t:
                    native(b, feed(raw, cursor), "two")
                    cursor += 32
                h = f.take(b)
                audio = raw[t * FS : (t + 39) * FS]
                if context == "quiet":
                    # Ask for the same real speaking prefix after a common quiet state.
                    at = d["offset"] + d["restart"]
                    audio = raw[at * FS : (at + 39) * FS]
                assert np.any(audio) and len(audio) == 39 * FS
                variants = ["working", "inline", "prefetch"]
                rng.shuffle(variants)
                results = {}
                for kind in variants:
                    stop_at = (13, 155, 207, 354)[(i + int(bool(t))) % 4]
                    results[kind] = check(b, h, audio, kind, stop_at)
                for prop in ("prefix", "suffix", "noise"):
                    assert results["inline"][prop] == results["prefetch"][prop]
                assert results["working"]["noise"] == results["inline"]["noise"]
                for item in results.values():
                    f.append(
                        "prefill.jsonl", dict(key=d["key"], context=context, **item)
                    )
                count += 1
                f.put(b, h)
                print(count, context, d["key"], f.check_temp())
    f.write(
        "complete.json", {"pairs": count, "abort_checks": count * 4, "release": False}
    )


if __name__ == "__main__":
    main()
