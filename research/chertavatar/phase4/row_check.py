"""Can the same frozen text attention preserve exact bits with fewer queries?

Observe real BF16 video queries and alternative text rows on the same
render. Change only how many *queries* share a launch. Keep a dense
permutation and repeated ordinary attention as controls.
"""

import argparse
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

from .route import indices

SIZES = (18, 32, 64, 65, 96, 128, 129, 160, 192, 193, 256, 257, 320, 384)
BATCH = (2, 3, 4, 6, 8)


def capture(b):
    import fixed as f

    from phase3.engine import Renderer
    from phase3.interval_cues import section

    saved = []

    def observe(fn, j):
        def store(q, k, v, heads, mask=None):
            h = heads
            y = fn(q, k, v, h, mask)
            if mask is not None or q.shape[0] != 1:
                raise ValueError("Expect unmasked sample")
            saved.append(
                (j, fn, q[:, section(q.shape[1])].clone(), k.clone(), v.clone(), h)
            )
            return y

        return store

    with ExitStack() as scope:
        for j in range(16, 32):
            m = b.modules.transformer.velocity_model.transformer_blocks[j].attn2
            scope.enter_context(
                patch.object(m, "attention_function", observe(m.attention_function, j))
            )
        Renderer(b).render(np.zeros(f.FS * 23, np.int16), 2, "quiet")
    if len(saved) != 32:
        raise ValueError("Expected 16 layers, two evaluations")
    return saved


def variable(small, k, v, heads, seq, length, limit):
    """One sequence with 18 real queries. Probe the launch size separately."""
    import torch

    shape = (k.size(1), heads, -1)
    return torch.ops.aten._flash_attention_forward.default(
        small.view(18, heads, -1),
        k.view(*shape),
        v.view(*shape),
        seq,
        length,
        limit,
        k.size(1),
        0.0,
        False,
        False,
    )[0].view_as(small)


def compare(sample, roi, trace):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    layer, fn, q, k, v, h = sample
    if (
        q.size(1) != 384
        or q.dtype != torch.bfloat16
        or k.dtype != q.dtype
        or k.shape != v.shape
    ):
        raise ValueError("Unexpected projection bank")
    dense = fn(q, k, v, h, None)
    ref = dense.index_select(1, roi)
    rest = torch.arange(384, device=q.device)
    ix = torch.cat((roi, rest[~torch.isin(rest, roi)]))
    seq = torch.tensor([0, 18], device=q.device, dtype=torch.int32)
    length = torch.tensor([0, k.size(1)], device=q.device, dtype=torch.int32)
    small = q.index_select(1, roi)

    def run(mode, n):
        if mode == "copy":
            return fn(q, k, v, h, None).index_select(1, roi)
        if mode == "pack":
            return fn(q.index_select(1, ix[:n]), k, v, h, None)[:, :18]
        if mode == "varlen":
            return variable(small, k, v, h, seq, length, n)
        if mode == "batch":
            return fn(
                small.expand(n, -1, -1),
                k.expand(n, -1, -1),
                v.expand(n, -1, -1),
                h,
                None,
            )[:1]
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            y = fn(q if n == 384 else small, k, v, h, None)
            return y.index_select(1, roi) if n == 384 else y

    modes = [
        ("copy", 384),
        *(("pack", m) for m in SIZES),
        *(("batch", m) for m in BATCH),
        ("flash", 18),
        ("flash", 384),
        ("varlen", 18),
        ("varlen", 384),
    ]
    for mode, n in modes:
        alt = run(mode, n)
        if trace and (mode == "copy" or n in (18, 65, 128, 3, 4, 129, 257, 384)):
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as prof:
                alt = run(mode, n)
                torch.cuda.synchronize()
            kernels = sorted(
                {
                    e.name[:250]
                    for e in prof.events()
                    if "attention" in e.name.lower()
                    or "fmha" in e.name.lower()
                    or "flash" in e.name.lower()
                }
            )
        else:
            kernels = []
        err = (ref.float() - alt.float()).abs()
        yield {
            "layer": layer,
            "mode": mode,
            "n": n,
            "values": err.numel(),
            "different": int(torch.count_nonzero(err)),
            "max": float(err.max()),
            "mae": float(err.mean()),
            "kernels": kernels,
        }


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    import fixed as f
    import torch

    from phase3 import thermal
    from phase3.lip_attention import location
    from phase3.rollout import open_portrait

    b = f.start()
    count = 0
    with torch.inference_mode(), f.sampler(b, 2):
        before = thermal.sample()
        for who in ("call07", "call02"):
            open_portrait(b, who, 86217)
            roi = torch.tensor(indices(location(who)), device=b.device)
            for i, s in enumerate(capture(b)):
                if count == 0:
                    f.write(
                        "shape.json",
                        {
                            "fn": str(s[1]),
                            "query": list(s[2].shape),
                            "key": list(s[3].shape),
                            "heads": s[-1],
                        },
                    )
                for record in compare(s, roi, count == 0):
                    f.append("read.jsonl", dict(key=who, step=i // 16, **record))
                    count += 1
            print(who, count, flush=True)
        f.write(
            "complete.json",
            {
                "rows": count,
                "thermal_us": thermal.verify(before, thermal.sample()),
                "release": False,
            },
        )


if __name__ == "__main__":
    main()
