"""Compare native and independently issued audio windows on identical recordings."""

import argparse
import random
from dataclasses import replace
from pathlib import Path

import fixed as f
import history
import numpy as np
import torch
from inputs import cases, digest
from phase1_sweep import feed, pcm, record, shifted

FS = f.FS


def native(b, audio, mode):
    if mode == "two":
        from unittest.mock import patch

        with patch.object(b, "warm_profile", "speaking"):
            return f.gen(b, audio).frames
    if mode == "joint":
        return f.gen(b, audio).frames
    # This is the pre-existing playground's temporary implementation. It waits for
    # all 39 ticks and returns one packet even though the two passes are separate.
    limited = replace(
        audio, pcm=audio.pcm.copy(), lookahead=np.zeros_like(audio.lookahead)
    )
    limited.pcm[23 * FS :] = 0
    state, kv, left = f.take(b), {}, []
    cache = history.worker.ARFeatureCache()
    front = history.prefix(b, state, limited, kv, left, "speaking", cache)
    back = history.suffix(b, state, audio, cache, kv, left, "speaking")
    return np.concatenate([front, back])


def run(b, h, d, mode, first_proof):
    x = pcm(d)
    end = 224 if first_proof else (d["offset"] + d["restart"] + 26) // 32 * 32 + 32
    f.put(b, h)
    times, frames = [], []
    torch.cuda.reset_peak_memory_stats()
    if mode not in {"joint", "temporary", "two"}:
        from research.chertavatar.phase2.windows import WindowRenderer

        step, look = (16, 7) if mode == "cue7" else map(int, mode.split("+"))
        runner = WindowRenderer(b, step, look)
    else:
        step, look = 32, 7
    last_cue = None
    for t in range(0, end, step):
        if mode in {"joint", "temporary", "two"}:
            y, ms = f.timed(native, b, feed(x, t), mode)
            kept = 0
        else:
            # No access to future PCM from within the render call.
            observed = x[t * FS : (t + step + look) * FS].copy()
            profile = None if mode == "cue7" else "speaking"
            y, ms = f.timed(runner.render, observed, 2, profile)
            kept = runner.retained_bytes()
            if mode == "cue7":
                cue = runner.cursor.state[-1]
                expected = 0
                if np.any(np.abs(observed[: step * FS].astype(np.int32)) > 2):
                    expected = 1 + (last_cue.speech_chunks if last_cue else 0)
                assert cue.epoch == 2 and cue.speech_chunks == expected
                last_cue = cue
        assert y.shape == (step, 384, 512, 3)
        frames.append(y)
        times.append(ms)
        f.append(
            "packets.jsonl",
            {
                "key": d["key"],
                "shift": d["shift"],
                "method": mode,
                "tick": t,
                "ms": ms,
                "retained": kept,
                "allocated": torch.cuda.memory_allocated(),
                "peak": torch.cuda.max_memory_allocated(),
                "stages": b.last_stage_ms,
                "cue": last_cue.profile if last_cue else None,
            },
        )
    assert b.position == (f.START + end) * FS
    data = np.concatenate(frames)
    if first_proof:
        assert f.hasharr(b.generator.get_state()) == d["expected"]["noise"]
        if mode == "joint":
            assert (
                f.hasharr(data[d["offset"] : d["offset"] + 152]) == d["expected"]["rgb"]
            )
    record(
        d,
        mode,
        data,
        times,
        verified=first_proof and mode == "joint",
        first_ticks=step + look,
        full_sha=f.hasharr(data),
        noise_sha=f.hasharr(b.generator.get_state()),
        peak=torch.cuda.max_memory_allocated(),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=["joint", "temporary"])
    parser.add_argument("--shifts", nargs="+", type=int, default=[0, 8, 16, 24])
    parser.add_argument("--cases", nargs="+", type=int, default=[0, 1])
    args = parser.parse_args()
    rows = cases()
    f.write(
        "protocol.json",
        dict(
            **vars(args),
            sources={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        ),
    )
    b = f.start()
    rng = random.Random(1402)
    count = 0
    with f.sampler(b, 2):
        initial = {}
        for shift in args.shifts:
            for i in args.cases:
                d = shifted(rows[i], shift)
                if i not in initial:
                    initial[i] = f.fresh(b, d["who"], d["seed"]), b.reference
                h, b.reference = initial[i]
                b.seed = d["seed"]
                methods = list(args.methods)
                rng.shuffle(methods)
                for mode in methods:
                    run(b, h, d, mode, shift == 0 and not d["warnings"])
                    count += 1
                    print(
                        count,
                        d["key"],
                        shift,
                        mode,
                        f.check_temp() if count % 2 == 0 else "",
                    )
    f.write("complete.json", {"clips": count, "release": False})


if __name__ == "__main__":
    main()
