"""A synchronized CUPTI work census of four-step 4:3 front and back packets."""

import argparse
import json
import sys
import time


def classify(name):
    s = name.lower()
    # Match software kernels first and avoid collapsing cuDNN implicit GEMMs
    # that identify their operation in the symbol.
    if "flash" in s or "fmha" in s or "attention" in s:
        return "attention"
    if any(x in s for x in ("conv", "cudnn", "xmma_fprop", "xmma_wgrad")):
        return "convolution"
    if any(x in s for x in ("gemm", "cutlass", "cublas", "_tn_", "_nt_")):
        return "matrix"
    if "memcpy" in s or "copy" in s or "vectorized_copy" in s:
        return "copy"
    if any(
        x in s
        for x in (
            "elementwise",
            "reduce_kernel",
            "layer_norm",
            "rms",
            "vectorized_element",
        )
    ):
        return "elementwise"
    return "other"


def run(source):
    import fixed as f
    import numpy as np
    import torch
    from phase3 import thermal
    from phase3.engine import Renderer
    from phase4.deferred import install

    from . import baseline as b

    src = f.ROOT.parent / source
    args = json.loads((src / "protocol.json").read_text())
    if not (src / "complete.json").exists() or not (
        args["trim"]
        and args["serial"]
        and args["defer"]
        and args["steps"] == 4
        and args["look"] == 7
        and args["modes"] == "fast"
    ):
        raise ValueError("Need a completed four-step 16+7 trimmed control")
    x = b.signal(args["blocks"])
    if (f.WIDTH, f.HEIGHT, f.hasharr(x)) != (
        args["width"],
        args["height"],
        args["pcm"],
    ):
        raise ValueError("Control changed")
    ref = {
        t["i"]: t
        for t in map(json.loads, (src / "blocks.jsonl").read_text().splitlines())
        if t["portrait"] == "call02"
    }
    f.write("protocol.json", dict(source=source, **args))
    z = f.start()
    counts = []
    with torch.inference_mode(), b.solver(z, 4):
        seed = args["seed"]
        warm, _ = b.open_portrait(z, "call02", seed)
        g = b.engine(
            z,
            args["drop"],
            serial=True,
            preflight=args["preflight"],
            resident=args["resident"],
        )
        install(g)
        g.defer_prefix = True
        torch.cuda.empty_cache()
        b.measure(z, warm, x, 0, "fast", g, trim=True)
        torch.cuda.empty_cache()
        time.sleep(6.0)
        state, initial, _ = b.pose(z, "call02", seed + 1)
        opening = json.loads((src / "guards.jsonl").read_text().splitlines()[0])
        if opening["initial"] != f.hasharr(initial):
            raise ValueError("Profile starts from a different state")
        time.sleep(6.0)
        before = thermal.sample()
        for i in range(6):
            if i not in (2, 5):
                state, images, _ = b.measure(z, state, x, 32 * i, "fast", g, trim=True)
            else:
                f.put(z, state)
                r = Renderer(z, engine=g, trim=True)
                parts = []
                for side in range(2):
                    start = i * 32 + 16 * side
                    observed = x[start * f.FS : (start + 23) * f.FS]
                    torch.cuda.synchronize()
                    time.sleep(2.0)
                    with torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CUDA]
                    ) as prof:
                        parts.append(r.render(observed, 2, None))
                        torch.cuda.synchronize()
                    stats = []
                    for e in prof.key_averages():
                        if e.self_device_time_total > 0:
                            stats.append(
                                dict(
                                    name=e.key,
                                    ms=e.self_device_time_total / 1000,
                                    count=int(e.count),
                                    group=classify(e.key),
                                )
                            )
                    if not stats or sum(q["count"] for q in stats) < 100:
                        raise ValueError("No useful device profile")
                    f.write(
                        f"pass{i}_{side}.json",
                        dict(block=i, side=side, stats=z.last_stage_ms, kernels=stats),
                    )
                    counts.append(sum(q["count"] for q in stats))
                    print(i, side, counts[-1], flush=True)
                    del prof
                images = np.concatenate(parts)
                state = f.take(z)
            if f.hasharr(images) != ref[i]["sha"] or b.digest(state) != ref[i]["state"]:
                raise ValueError("Profiling changed the output")
            time.sleep(2.0)
        thermal.verify(before, thermal.sample())
    f.write("complete.json", dict(passes=4, verified=6, counts=counts))


def main():
    from realtime import geometry

    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("size", choices=["512x384", "640x480"])
    a = p.parse_args()
    if "fixed" in sys.modules or "realtime.contracts" in sys.modules:
        raise RuntimeError("Configure geometry before worker")
    geometry.WIDTH, geometry.HEIGHT = map(int, a.size.split("x"))
    run(a.source)


if __name__ == "__main__":
    main()
