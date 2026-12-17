"""Compare SDPA implementations on the actual video attention tensors.

Capture the first speech block. Each site sees both solver evaluations on
each half, including the much longer first pass over the history. Keep
original strides and measure the whole layout conversion into and out of
the backend. The worker uses batch one without an attention mask here.
"""

import argparse
import random
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .matrix_probe import BATCH, REPLAY, SITES, time_replays

METHODS = ("default", "flash", "cudnn")


def tap(b, label):
    import fixed as f
    from phase1_sweep import pcm

    from phase3.bench import render
    from phase3.engine import Renderer

    x, r = pcm(label), Renderer(b)
    start = next(
        i
        for i in range(0, 192, 32)
        if abs(x[i * f.FS : (i + 32) * f.FS].astype(float)).max() >= 512
    )
    for t in range(0, start, 16):
        render(b, r, x, t, "speaking")
    samples = {i: [] for i in SITES}

    def record(key, q, k, v, heads, y):
        layer, route = divmod(key[1], 4)
        if route == 0 and layer in samples:
            if (
                q.ndim != 3
                or k.shape != v.shape
                or q.shape != y.shape
                or q.size(0) != 1
                or q.size(2) != k.size(2)
                or q.size(2) != heads * 128
                or any(t.dtype != torch.bfloat16 for t in (q, k, v, y))
            ):
                raise ValueError("Unexpected dense video attention layout")
            # The eager engine does not recycle any replay workspaces.
            samples[layer].append((q, k, v, heads, y))
        return y

    r.engine.enhance = record
    for step in (0, 16):
        render(b, r, x, start + step, "speaking")
    return samples, start


def capture(method, sample):
    q, k, v, heads, target = sample

    def execute():
        x = (t.view(1, -1, heads, 128).transpose(1, 2) for t in (q, k, v))
        y = torch.nn.functional.scaled_dot_product_attention(*x)
        return y.transpose(1, 2).reshape_as(q)

    from contextlib import nullcontext

    mode = nullcontext()
    if method != "default":
        mode = sdpa_kernel(
            SDPBackend.FLASH_ATTENTION
            if method == "flash"
            else SDPBackend.CUDNN_ATTENTION
        )
    with mode:
        for _ in range(3):
            execute()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            out = execute()
    for _ in range(3):
        g.replay()
    saved = out.clone()
    g.replay()
    if not torch.equal(out, saved) or not torch.isfinite(out).all():
        raise ValueError("Unstable replay")
    if method == "default" and not torch.equal(out, target):
        raise ValueError("Check reference kernel and strides")
    diff = out.float() - target.float()
    return (g, out), {
        "rel": (diff.norm() / target.float().norm()).item(),
        "maximum": diff.abs().max().item(),
        "match": torch.equal(out, target),
        "stride": list(out.stride()),
        "backend": method,
    }


def compare(sample, rng):
    plans, scores, runs = {}, [], []
    for m in METHODS:
        plans[m], score = capture(m, sample)
        scores.append(score)
    for i in range(REPLAY):
        order = list(plans)
        rng.shuffle(order)
        for m in order:
            runs.append({"backend": m, "repeat": i, "ms": time_replays(plans[m][0])})
    return scores, runs


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, choices=(512, 640, 768), required=True)
    args = parser.parse_args()
    if args.width == 768:
        from realtime import geometry

        geometry.WIDTH, geometry.HEIGHT = 768, 576
    import fixed as f
    from inputs import cases, digest
    from phase1_sweep import shifted

    from phase3 import thermal

    if f.WIDTH != args.width or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("Run this on one H100 in a fresh interpreter")
    rng = random.Random(4831)
    row = shifted(cases()[0], 0)
    row["seed"] += 30001
    b = f.start()
    with f.sampler(b, 2):
        f.fresh(b, row["who"], row["seed"])
        samples, start = tap(b, row)
    f.write(
        "protocol.json",
        {
            "key": row["key"],
            "width": args.width,
            "layers": SITES,
            "start": start,
            "repeats": REPLAY,
            "batch": BATCH,
            "methods": METHODS,
            "torch": str(torch.__version__),
            "cudnn": torch.backends.cudnn.version(),
            "code": digest(Path(__file__)),
        },
    )
    before = thermal.sample()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for layer, sequence in samples.items():
            if len(sequence) != 4:
                raise ValueError("Missing video attention inputs")
            for i, sample in enumerate(sequence):
                scores, runs = compare(sample, rng)
                q, k, v, heads, _ = sample
                common = {
                    "layer": layer,
                    "step": i,
                    "width": args.width,
                    "heads": heads,
                    "n": q.size(1),
                    "m": k.size(1),
                }
                for s in scores:
                    f.append(
                        "accuracy.jsonl",
                        dict(
                            **common, **s, strides=[list(t.stride()) for t in (q, k, v)]
                        ),
                    )
                for s in runs:
                    f.append("batches.jsonl", dict(**common, **s))
                print(layer, i, q.size(1), k.size(1), f.check_temp(), flush=True)
        stream.synchronize()
    f.write(
        "complete.json",
        {
            "thermal_us": thermal.verify(before, thermal.sample()),
            "batches": len(SITES) * 4 * len(METHODS) * REPLAY,
            "release": False,
        },
    )


if __name__ == "__main__":
    main()
