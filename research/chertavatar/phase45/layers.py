"""Localize changes by solver evaluation and transformer layer on a frozen control.

Instrumentation has overhead. Do not time a system with hooks against one without.
"""

import argparse
from collections import defaultdict
from contextlib import ExitStack

import fixed as f
import torch
from phase1_sweep import feed

from phase3 import thermal
from phase3.rollout import open_portrait, waveform

PARTS = (
    "attn1",
    "attn2",
    "ff",
    "audio_attn1",
    "audio_attn2",
    "audio_ff",
    "audio_to_video_attn",
    "video_to_audio_attn",
)


class Observe:
    def __init__(self, blocks, stack, features):
        self.events = []
        self.features = features
        self.z = {}
        self.rows = []
        self.counts = defaultdict(int)
        for i, block in enumerate(blocks):
            if self.features:
                stack.enter_context(
                    block.register_forward_hook(self.distance(i), with_kwargs=True)
                )
            else:
                for name in (*PARTS, "block"):
                    module = block if name == "block" else getattr(block, name)
                    begin, end = self.region(i, name)
                    stack.enter_context(module.register_forward_pre_hook(begin))
                    stack.enter_context(module.register_forward_hook(end))

    def region(self, i, name):
        def begin(*args):
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.start[i, name] = event

        def end(*args):
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.events.append(
                (i, name, self.counts[i, name], self.start.pop((i, name)), event)
            )
            self.counts[i, name] += 1

        return begin, end

    def distance(self, i):
        def record(module, args, kwargs, output):
            step = self.counts[i, "delta"]
            for name, xin, xout in zip(
                ["video", "audio"],
                args[:2]
                if len(args) >= 2
                else [kwargs.get("video"), kwargs.get("audio")],
                output,
                strict=True,
            ):
                n = xout.x.shape[1]
                # Compare the last, active 1/3 of history on the initial call
                # to the active tokens only on subsequent calls.
                if not step:
                    if n % 3:
                        raise ValueError("Unrecognized history length")
                    self.sizes[i, name] = n // 3
                active = self.sizes[i, name]
                if n not in (active, active * 3) or n != xin.x.shape[1]:
                    raise ValueError("Unexpected token axis")
                # Deterministically sample across tokens and channels.
                a = xin.x[0, -active::3, ::8].flatten().float()
                b = xout.x[0, -active::3, ::8].flatten().float()
                d = b - a

                def v(x):
                    return torch.linalg.vector_norm(x).clamp_min(1e-7)

                prev = self.z.get((i, name), torch.zeros_like(d))
                metrics = torch.stack(
                    [
                        v(d) / v(a),
                        v(d - prev) / v(d),
                        (a @ b) / (v(a) * v(b)),
                        (d @ prev) / (v(d) * v(prev)),
                    ]
                )
                self.rows.append((i, name, step, n, metrics))
                self.z[i, name] = d
            self.counts[i, "delta"] += 1

        return record

    def reset(self):
        self.start = {}
        self.sizes = {}
        self.z.clear()
        self.events.clear()
        self.rows.clear()
        self.counts.clear()

    def save(self, n, y):
        torch.cuda.synchronize()
        rows = []
        for i, name, step, a, b in self.events:
            rows.append(
                {"layer": i, "part": name, "step": step, "ms": a.elapsed_time(b)}
            )
        for i, name, step, tokens, z in self.rows:
            rel, change, cos, align = z.tolist()
            rows.append(
                {
                    "layer": i,
                    "part": name,
                    "step": step,
                    "tokens": tokens,
                    "rel": rel,
                    "change": change if step else None,
                    "cos": cos,
                    "align": align if step else None,
                }
            )
        if (
            self.start
            or set(self.counts.values()) != {4}
            or len(rows) != 48 * 4 * (2 if self.features else len(PARTS) + 1)
        ):
            raise ValueError(f"Missing hooks {len(rows)}")
        f.append(
            "layers.jsonl",
            {"index": n, "features": self.features, "sha": f.hasharr(y), "rows": rows},
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--portrait", default="call02")
    ap.add_argument("--blocks", type=int, default=6)
    a = ap.parse_args()
    b = f.start()
    x = waveform(a.blocks)
    with torch.inference_mode(), f.sampler(b, 4):
        blocks = b.modules.transformer.velocity_model.transformer_blocks
        start, _ = open_portrait(b, a.portrait, 20261217)
        thermal_start = thermal.sample()
        hashes = []
        for features in [False, True]:
            f.put(b, start)
            with ExitStack() as stack:
                obs = Observe(blocks, stack, features)
                for n in range(a.blocks):
                    obs.reset()
                    result = f.gen(b, feed(x, n * 32))
                    obs.save(n, result.frames)
                    if not features:
                        hashes.append(f.hasharr(result.frames))
                    elif hashes[n] != f.hasharr(result.frames):
                        raise ValueError("Replay diverged")
                    print(n, features, b.last_stage_ms)
        thermal.verify(thermal_start, thermal.sample())
        f.write("complete.json", dict(**vars(a), equal=len(hashes)))


if __name__ == "__main__":
    main()
