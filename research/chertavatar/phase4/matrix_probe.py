"""Cost and error of the video MLP and dense Q/K/V on real renderer inputs.

Run in an isolated worker. Only CPU scalar summaries are written to disk.
Repeat each test with the complete MLP, including conversions, activations,
bias and restoring BF16. The 4 calls keep their original tensor shapes.
"""

import argparse
import random
from contextlib import ExitStack
from pathlib import Path

import torch

from .precision import DIM, MLP, MODES

SITES = (4, 22, 42)
REPLAY = 12
BATCH = 9


PROJECTIONS = ("bf16", "kvView", "qkvView", "qkvCopy")


class Joint:
    """Same input rows only, separate outputs in Q/K/V order."""

    def __init__(self, module):
        from phase3.selective import hooked

        self.layers = (module.to_q, module.to_k, module.to_v)
        if any(
            type(m) is not torch.nn.Linear
            or m.bias is None
            or hooked(m)
            or m.weight.dtype != torch.bfloat16
            or m.in_features != m.out_features
            or m.weight.shape != self.layers[0].weight.shape
            for m in self.layers
        ):
            raise ValueError("Need three square unmodified BF16 projections")
        self.weight = torch.cat([m.weight for m in self.layers])
        self.bias = torch.cat([m.bias for m in self.layers])
        self.d = self.layers[0].in_features

    def run(self, x, method):
        if method == "bf16":
            return tuple(m(x) for m in self.layers)
        if method == "kvView":
            kv = torch.nn.functional.linear(
                x, self.weight[self.d :], self.bias[self.d :]
            )
            return self.layers[0](x), *kv.chunk(2, -1)
        if method in ("qkvView", "qkvCopy"):
            qkv = torch.nn.functional.linear(x, self.weight, self.bias).chunk(3, -1)
            return tuple(t.contiguous() for t in qkv) if method == "qkvCopy" else qkv
        raise ValueError("Unknown projection method")


def tap(b, label, *, project=False):
    import fixed as f
    from phase1_sweep import pcm

    from phase3.bench import render
    from phase3.engine import VIDEO_TOKENS, Renderer

    x = pcm(label)
    r = Renderer(b)
    # Reach a block containing actual audio in the scored phrase.
    start = next(
        i
        for i in range(0, 192, 32)
        if abs(x[i * f.FS : (i + 32) * f.FS].astype(float)).max() >= 512
    )
    for t in range(0, start, 16):
        render(b, r, x, t, "speaking")
    out = {i: [] for i in SITES}

    def record(i):
        def hook(layer, args, value):
            if (
                args[0].shape[0] != 1
                or args[0].shape[2] != DIM
                or args[0].shape != value.shape
            ):
                raise ValueError("Unexpected MLP shape")
            out[i].append((args[0].clone(), value.clone()))

        return hook

    with ExitStack() as ctx:
        for i in SITES:
            block = b.modules.transformer.velocity_model.transformer_blocks[i]
            module = block.attn1.to_q if project else block.ff
            ctx.enter_context(module.register_forward_hook(record(i)))
        for step in (0, 16):
            render(b, r, x, start + step, "speaking")
    for values in out.values():
        if [y.size(1) for y, _ in values] != [
            3 * VIDEO_TOKENS,
            VIDEO_TOKENS,
            VIDEO_TOKENS // 2,
            VIDEO_TOKENS // 2,
        ]:
            raise ValueError(
                "Check model call shapes: " + str([tuple(y.shape) for y, _ in values])
            )
    return out, start


def graph(mlp, method, x):
    for _ in range(3):
        mlp.run(x, method)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        y = mlp.run(x, method)
    for _ in range(3):
        g.replay()
    values = y if isinstance(y, tuple) else (y,)
    saved = [t.clone() for t in values]
    g.replay()
    if not all(
        torch.equal(t, s) and torch.isfinite(t).all()
        for t, s in zip(values, saved, strict=True)
    ):
        raise ValueError("Nonfinite or unstable graph replay for " + method)
    return g, y


def time_replays(g):
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    for _ in range(BATCH):
        g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) / BATCH


def profile(mlp, pair, rng, modes=MODES):
    x, target = pair
    if isinstance(mlp, Joint):
        q, k, v = mlp.run(x, "bf16")
        if not torch.equal(q, target):
            raise ValueError("Reference query on copied rows changed")
        target = torch.stack((q, k, v))
    plans = {}
    results = []
    for method in modes:
        g, y = graph(mlp, method, x)
        plans[method] = g, y
        if isinstance(y, tuple):
            if method == "qkvCopy" and not all(m.is_contiguous() for m in y):
                raise ValueError("Packed projection left a strided output")
            y = torch.stack(y)
        delta = y.float() - target.float()
        results.append(
            {
                "method": method,
                "relative": (
                    delta.norm() / target.float().norm().clamp_min(1e-8)
                ).item(),
                "peak": delta.abs().max().item(),
                "match": torch.equal(y, target),
                "rows": y.size(-2),
            }
        )
    if not results[0]["match"]:
        raise ValueError("BF16 microbenchmark did not reproduce the real layer")
    trials = []
    # Keep every graph's result alive throughout sampling.
    for j in range(REPLAY):
        order = list(modes)
        rng.shuffle(order)
        for m in order:
            z = time_replays(plans[m][0])
            trials.append({"method": m, "repeat": j, "ms": z})
    return results, trials


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, choices=[512, 640, 768], required=True)
    parser.add_argument("--project", action="store_true")
    args = parser.parse_args()
    modes = PROJECTIONS if args.project else MODES
    if args.width == 768:
        from realtime import geometry

        geometry.WIDTH, geometry.HEIGHT = 768, 576
    import fixed as f
    from inputs import cases, digest
    from phase1_sweep import shifted

    from phase3 import thermal

    if f.WIDTH != args.width or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError(
            "Requires the pinned H100 research worker and a fresh process"
        )
    rng = random.Random(4831)
    row = shifted(cases()[0], 0)
    row["seed"] += 30001
    b = f.start()
    with f.sampler(b, 2):
        f.fresh(b, row["who"], row["seed"])
        samples, start = tap(b, row, project=args.project)
    f.write(
        "protocol.json",
        {
            "layers": SITES,
            "repeats": REPLAY,
            "batch": BATCH,
            "key": row["key"],
            "start": start,
            "width": args.width,
            "methods": modes,
            "files": {
                n: digest(Path(__file__).with_name(n))
                for n in ("matrix_probe.py", "quantize.py", "precision.py")
            },
        },
    )
    before = thermal.sample()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for layer in SITES:
            block = b.modules.transformer.velocity_model.transformer_blocks[layer]
            mlp = (
                Joint(block.attn1)
                if args.project
                else MLP(block.ff.net[0].proj, block.ff.net[2])
            )
            for pass_id, pair in enumerate(samples[layer]):
                averages, trials = profile(mlp, pair, rng, modes)
                for name, parts in (("accuracy", averages), ("batches", trials)):
                    for part in parts:
                        f.append(
                            name + ".jsonl",
                            {
                                "layer": layer,
                                "step": pass_id,
                                "width": args.width,
                                **part,
                            },
                        )
                print(layer, pass_id, averages[0]["rows"], f.check_temp(), flush=True)
            del mlp
        stream.synchronize()
    f.write(
        "complete.json",
        {
            "thermal_us": thermal.verify(before, thermal.sample()),
            "batches": len(SITES) * 4 * len(modes) * REPLAY,
            "release": False,
        },
    )


if __name__ == "__main__":
    main()
