"""Profile one warmed transformer/decoder pass to rank remaining GPU work.

Wall times in the paired bench are authoritative. Kernel durations from
CUPTI include instrumentation overhead and are only for prioritization.
"""

import argparse
import time

import fixed as f
import torch
from inputs import cases
from phase1_sweep import pcm, shifted

from . import thermal
from .appearance import Calibrate
from .engine import Renderer
from .graphs import streaming, streaming_options


@torch.inference_mode()
def main(*, cooldown_s=0):
    p = argparse.ArgumentParser()
    streaming_options(p)
    p.add_argument("--calibrate", action="store_true")
    args = p.parse_args()
    f.write("protocol.json", {**vars(args), "cooldown_s": cooldown_s})
    b = f.start()
    d = shifted(cases()[0], 0)
    x = pcm(d)
    with f.sampler(b, 2):
        c = Calibrate()
        with b.modules.video_decoder.conv_norm_out.register_forward_hook(c.observe):
            h = f.fresh(b, d["who"], d["seed"])
        g = streaming(args)
        g.prime(b)

        def make():
            return Renderer(
                b,
                engine=g,
                gain=float(args.calibrate),
                appearance=c.anchor.hook("balance") if args.calibrate else None,
            )

        # Include speech on both branches, so there is no layout compilation
        # or initial pixel check in the measured pair.
        r = make()
        for t in range(0, 96, 16):
            r.render(x[t * f.FS : (t + 23) * f.FS].copy(), 2, "speaking")
        f.put(b, h)
        r = make()
        for t in range(0, 64, 16):
            r.render(x[t * f.FS : (t + 23) * f.FS].copy(), 2, "speaking")
        # Back-to-back warmup can saturate the GPU before the profiler
        # captures either kernel list. This wait is outside both profiles.
        if cooldown_s:
            torch.cuda.synchronize()
            time.sleep(cooldown_s)
        before = thermal.sample()
        for t in (64, 80):
            if t == 80 and cooldown_s:
                time.sleep(cooldown_s)
            observed = x[t * f.FS : (t + 23) * f.FS].copy()
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            ) as prof:
                r.render(observed, 2, "speaking")
                torch.cuda.synchronize()
            kernels = sorted(
                [
                    {
                        "name": e.key,
                        "total_ms": round(e.self_device_time_total / 1000, 3),
                        "count": int(e.count),
                    }
                    for e in prof.key_averages()
                    if e.self_device_time_total > 0
                ],
                key=lambda x: -x["total_ms"],
            )
            f.write(f"pass{t}.json", {"stats": b.last_stage_ms, "kernels": kernels})
            print(t, len(kernels), f.check_temp())
        f.put(b, h)
    f.write(
        "complete.json",
        {
            "passes": 2,
            "thermal_us": thermal.verify(before, thermal.sample()),
            **g.stats(),
        },
    )


if __name__ == "__main__":
    main()
