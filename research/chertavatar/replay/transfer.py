"""Post-hoc two-step transfer check. No fitting, same 8 recorded examples."""

import random
from dataclasses import replace
from unittest.mock import patch

import fixed as f
import numpy as np
import torch
from fixed import FS, timed
from inputs import ASSETS
from inputs import cases as load_cases


def level(x):
    a = x.astype(np.float64).reshape(32, FS) / 32768.0
    return (10 * np.log10(np.mean(a * a, axis=1).clip(1e-10)) > -46).sum().item()


@torch.inference_mode()
def main():
    cases = load_cases()
    b = f.start()
    with f.sampler(b, 2):
        for num, d in enumerate(cases):
            x = np.pad(
                np.fromfile(
                    (ASSETS / "continuous") / d["source"] / "recorded.pcm", dtype="<i2"
                ),
                (FS * d["offset"], 64 * FS),
            )

            def full(t, x=x):
                return f.feed(x[t * FS : (t + 39) * FS], t, 32)

            f.fresh(b, d["who"], d["seed"])
            before = [f.gen(b, full(t)).frames for t in [0, 32]]
            h = f.take(b)
            counts = [level(full(t).pcm) for t in [64, 96]]
            mapping = {
                (False, False): "joint",
                (True, False): "prior",
                (False, True): "restart",
                (True, True): "both",
            }
            gate = mapping[tuple(n == 0 for n in counts)]
            order = list(mapping.items())
            random.Random(8201 + num).shuffle(order)
            results = {}
            for flags, name in order:
                f.put(b, h)
                trace = []
                frames = before.copy()
                profiles = []
                for t, change in zip((64, 96), flags):
                    a = full(t)
                    cue = b.listening.preview(a)
                    if change:
                        cue = replace(cue, profile="quiet")
                    profiles.append(cue.profile)
                    # Preserve the original speech counter and all audio.
                    with patch.object(b.listening, "preview", lambda _, cue=cue: cue):
                        y, ms = timed(f.gen, b, a)
                    frames.append(y.frames)
                    trace.append(ms)
                for t in [128, 160, 192]:
                    frames.append(f.gen(b, full(t)).frames)
                z = np.concatenate(frames)[d["offset"] : d["offset"] + 152]
                if name == "joint":
                    assert f.hasharr(z) == d["expected"]["rgb"]
                assert f.hasharr(b.generator.get_state()) == d["expected"]["noise"]
                results[name] = {"rgb": f.save(z), "ms": trace, "profiles": profiles}
            f.append(
                "human.jsonl",
                dict(d, results=results, rms_choice=gate, rms_counts=counts),
            )
            print("transfer", num, counts, gate, f.check_temp())
    f.write("complete.json", {"n": 8, "release": False})


if __name__ == "__main__":
    main()
