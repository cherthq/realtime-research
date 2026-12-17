"""H100 invariants for one checkpointed branch, including its discarded futures."""

from dataclasses import fields, is_dataclass
from pathlib import Path

import fixed as f
import numpy as np
import torch
from inputs import cases, digest

from .windows import WindowRenderer

FS = f.FS


def footprint(cp):
    """GPU storage held live by one snapshot, excluding model and portrait."""
    storages = {}

    def visit(x):
        if isinstance(x, torch.Tensor) and x.is_cuda:
            data = x.untyped_storage()
            storages[data.data_ptr()] = data.nbytes()
        elif is_dataclass(x):
            for field in fields(x):
                visit(getattr(x, field.name))
        elif isinstance(x, dict):
            for t in x.values():
                visit(t)
        elif isinstance(x, (tuple, list)):
            for t in x:
                visit(t)

    visit(cp)
    return sum(storages.values())


def compare(a, b):
    assert a[:2] == b[:2] and torch.equal(a[2], b[2])
    assert np.array_equal(a[3], b[3])
    assert f.exact(a[4], b[4]) and f.exact(a[5], b[5]) and a[6] == b[6]


def check(b, h, raw, look, strict):
    f.put(b, h)
    stream = WindowRenderer(b, 16, look, strict=strict)
    start = stream.cursor
    n = (16 + look) * FS
    quiet = np.zeros(n, dtype="<i2")
    talk = raw[:n].copy()
    assert np.any(talk)
    torch.cuda.reset_peak_memory_stats()

    def idle():
        return stream.render(quiet, 1, "speaking", idle_pair=True)

    (prefix, idle_tail, idle_end), front_ms = f.timed(idle)
    mid = stream.cursor
    assert mid.position == h[0] + 16 * FS and idle_end.position == h[0] + 32 * FS
    kept = footprint(mid)
    cache_bytes = stream.retained_bytes()
    # First produce an unrelated continuation and even advance into the next
    # block. Then rewind using a retained mid-block checkpoint.
    stream.restore(idle_end)
    stream.render(quiet, 1, "speaking")
    _, restore_ms = f.timed(stream.restore, mid)

    def speak():
        return stream.render(talk, 2, "speaking")

    speech, suffix_ms = f.timed(speak)
    expected = stream.cursor.state
    assert not np.array_equal(speech, idle_tail)
    assert np.array_equal(
        expected[3], np.concatenate((quiet[: 16 * FS], talk[: 16 * FS]))
    )
    stream.restore(mid)
    repeated, repeat_ms = f.timed(speak)
    compare(expected, stream.cursor.state)
    assert np.array_equal(repeated, speech)
    stream.restore(start)
    fresh = stream.render(quiet, 1, "speaking")
    assert np.array_equal(fresh, prefix)
    clean = speak()
    assert np.array_equal(speech, clean)
    compare(expected, stream.cursor.state)
    assert torch.equal(expected[2], idle_end.state[2])
    stream.restore(idle_end)
    compare(f.take(b), idle_end.state)
    return {
        "look": look,
        "strict": strict,
        "prefix_ms": front_ms,
        "restore_ms": restore_ms,
        "suffix_ms": suffix_ms,
        "repeat_ms": repeat_ms,
        "state_bytes": kept,
        "kv_bytes": cache_bytes,
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "prefix_sha": f.hasharr(prefix),
        "speech_sha": f.hasharr(speech),
        "idle_sha": f.hasharr(idle_tail),
        "different_future": True,
        "identical_prefix": True,
        "same_state": True,
        "same_suffix": True,
    }


@torch.inference_mode()
def main():
    from phase1_sweep import pcm, shifted

    rows = cases()
    f.write(
        "protocol.json",
        {"sources": {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")}},
    )
    b = f.start()
    total = 0
    with f.sampler(b, 2):
        for i in [0, 1, 2, 3]:
            d = shifted(rows[i], 0)
            x = pcm(d)
            h = f.fresh(b, d["who"], d["seed"])
            raw = x[(d["offset"] + d["restart"]) * FS :]
            for strict, look in [(False, 7), (False, 3), (False, 0), (True, 7)]:
                report = check(b, h, raw, look, strict)
                f.append("proof.jsonl", {"key": d["key"], **report})
                total += 1
                print(
                    total,
                    d["key"],
                    look,
                    strict,
                    report["restore_ms"],
                    f.check_temp() if look == 0 else "",
                )
    f.write("complete.json", {"branches": total, "release": False})


if __name__ == "__main__":
    main()
