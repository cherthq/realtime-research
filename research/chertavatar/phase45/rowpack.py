"""Keep dispatch private to this research launch. Probe both old and new kernels."""

import argparse
import random
import runpy
import sys
import time
from pathlib import Path
from unittest.mock import patch


def load():
    from phase3 import rms

    module = rms.library(Path(__file__).with_suffix(".cu"))
    norm, rotation, scale = rms.compile_kernel()

    def bind(name, func):
        k = getattr(module, name)
        k.argtypes = func.argtypes
        k.restype = func.restype
        return k

    return (
        norm,
        {0: rotation, **{i: bind("stripe" + str(i), rotation) for i in (2, 4, 8)}},
        {0: scale, 1: bind("rowwise", scale)},
    )


def benchmark():
    import torch
    import fixed as f
    from phase3 import thermal

    _, rot, scale = load()
    rng = torch.Generator(device="cuda").manual_seed(173521)
    shuffler = random.Random(19216)
    stream = torch.cuda.Stream()
    before = thermal.sample()
    n = 8
    shape_count = 0

    def values(*shape):
        return torch.randn(
            (n, *shape), device="cuda", generator=rng, dtype=torch.bfloat16
        )

    def compare(x, funcs, arguments, task, layout):
        nonlocal shape_count
        graphs = {}
        reference = None
        y = torch.empty_like(x)

        def batch(fn):
            for i in range(n):
                code = fn(
                    y[i].data_ptr(), x[i].data_ptr(), *arguments(i), stream.cuda_stream
                )
                if code:
                    raise RuntimeError(f"CUDA failure {code}")

        for mode, kernel in funcs.items():
            batch(kernel)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                batch(kernel)
            y.zero_()
            g.replay()
            if reference is None:
                reference = y.clone()
            if not torch.equal(reference.view(torch.int16), y.view(torch.int16)):
                raise ArithmeticError(f"Rounding mismatch on {shape_count}, {mode}")
            graphs[mode] = g
        keys = list(funcs)
        _, rows, width = x.shape
        for rep in range(12):
            shuffler.shuffle(keys)
            for turn, mode in enumerate(keys):
                g = graphs[mode]
                g.replay()
                start = torch.cuda.Event(enable_timing=True)
                finish = torch.cuda.Event(enable_timing=True)
                start.record()
                g.replay()
                finish.record()
                finish.synchronize()
                if not torch.equal(reference.view(torch.int16), y.view(torch.int16)):
                    raise ArithmeticError(f"Repeat mismatch on {shape_count}, {mode}")
                f.append(
                    "primitive.jsonl",
                    dict(
                        site=shape_count,
                        task=task,
                        layout=layout,
                        rows=rows,
                        width=width,
                        rep=rep,
                        turn=turn,
                        mode=mode,
                        us=start.elapsed_time(finish) * 1000 / n,
                    ),
                )
        shape_count += 1
        time.sleep(0.075)

    with torch.inference_mode(), torch.cuda.stream(stream):
        for rows in [16, 32, 96, 384, 768, 600, 1200, 3000, 3600]:
            for width in (2048, 4096):
                x = values(rows, width)
                for heads in [32, 16] if width == 2048 else [64]:
                    d = width // heads // 2
                    c = values(heads, rows, d)
                    s = values(heads, rows, d)
                    for tag in ("normal", "swapped"):
                        if tag == "swapped":
                            c = c.transpose(1, 2).contiguous().transpose(1, 2)
                            s = s.transpose(1, 2).contiguous().transpose(1, 2)

                        def args(i):
                            return (
                                c[i].data_ptr(),
                                s[i].data_ptr(),
                                rows * width // 2,
                                heads,
                                d,
                                c.stride(1),
                                c.stride(2),
                            )

                        compare(x, rot, args, "rotate", f"{tag}{heads}")
                for residual in (0, 1):
                    groups = 3 if rows in (96, 3600) else 1
                    a = values(groups, width)
                    b = values(rows if residual else groups, width)

                    def inputs(i):
                        return (
                            a[i].data_ptr(),
                            b[i].data_ptr(),
                            width // 8,
                            width // 8,
                            width // 8,
                            rows // groups,
                            groups,
                            residual,
                        )

                    compare(
                        x, scale, inputs, "scale", "residual" if residual else "bias"
                    )
                thermal.verify(before, thermal.sample())
        stream.synchronize()
    f.write(
        "complete.json",
        dict(
            shapes=shape_count,
            verified=True,
            n=n,
            delta=thermal.verify(before, thermal.sample()),
        ),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["bench", "catalog", "raster"])
    p.add_argument("--pack", type=int, choices=(0, 2, 4, 8), default=0)
    p.add_argument("--rows", type=int, choices=(0, 1), default=0)
    a, rest = p.parse_known_args()
    if a.mode == "bench":
        if rest or a.pack or a.rows:
            raise ValueError("Benchmark enumerates its own settings")
        benchmark()
        return
    if not (a.pack or a.rows):
        raise ValueError("Use original entry point for both controls")
    from phase3 import rms
    import os
    import json

    norm, rot, scales = load()
    src = Path(os.environ["CHERT_OUTPUT"]) / os.environ["CHERT_JOB"]
    (src / "rowpack.json").write_text(json.dumps(vars(a)))
    sys.argv[1:] = rest
    with patch.object(
        rms, "compile_kernel", return_value=(norm, rot[a.pack], scales[a.rows])
    ):
        runpy.run_module("phase45." + a.mode, run_name="__main__")


if __name__ == "__main__":
    main()
