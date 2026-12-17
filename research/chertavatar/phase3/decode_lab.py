"""Isolated decoder cost, including real overlap shapes and pixel equivalence."""

import argparse
import copy
import time
from unittest.mock import patch

import fixed as f
import history
import torch
from inputs import cases
from phase1_sweep import pcm, shifted

from . import thermal
from .decoder import decode_slice
from .engine import Renderer


def measure(source, base, models, generator, inputs):
    for start, samples in inputs.items():

        def read(decoder, z, narrow=False, start=start):
            return decode_slice(
                source,
                z,
                decoder,
                25 + start,
                41 + start,
                generator=generator,
                narrow=narrow,
            )

        references = [read(base, z) for z in samples]
        for which, model in models.items():
            use = which == "halo"
            # Keep different cuDNN layout decisions separate from graph effects.
            fixed = samples[0].clone()
            for _ in range(2):
                read(model, fixed, narrow=use)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                out = read(model, fixed, narrow=use)

            def replay(z, fixed=fixed, graph=graph, out=out):
                fixed.copy_(z)
                graph.replay()
                return out

            for rep in range(3):
                # An uninterrupted string of VAE-only calls is hotter than
                # the workload. Cool between sets, outside every timed call.
                time.sleep(0.4)
                f.check_temp()
                for i, (z, y) in enumerate(zip(samples, references, strict=True)):
                    for capture in (0, 1) if rep % 2 else (1, 0):
                        x, ms = (
                            f.timed(replay, z)
                            if capture
                            else f.timed(read, model, z, use)
                        )
                        diff = (x.float() - y).abs()
                        f.append(
                            "layout.jsonl",
                            {
                                "method": which,
                                "part": start,
                                "graph": bool(capture),
                                "case": i,
                                "rep": rep,
                                "ms": ms,
                                "mae": diff.mean().item(),
                                "max": diff.max().item(),
                                "changed": int(torch.count_nonzero(diff)),
                            },
                        )
            print(which, start, f.check_temp(), flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--halo", action="store_true")
    args = p.parse_args()
    b = f.start()
    source = history.worker.decode_video
    inputs = {0: [], 16: []}
    with f.sampler(b, 2):
        for row in cases()[:2]:
            d = shifted(row, 0)
            h = f.fresh(b, d["who"], d["seed"])
            r = Renderer(b)
            signal = pcm(d)
            for t in range(0, 64, 16):

                def observe(z, *args, t=t, **kwargs):
                    inputs[t % 32].append(z.clone())
                    yield from source(z, *args, **kwargs)

                with patch.object(history.worker, "decode_video", observe):
                    r.render(signal[t * f.FS : (t + 23) * f.FS].copy(), 1, "speaking")
            f.put(b, h)
    assert all(len(x) == 4 for x in inputs.values())
    decoder = b.modules.video_decoder
    models = {"stock": decoder}
    if args.halo:
        models["halo"] = decoder
    else:
        models["channel"] = torch.nn.utils.convert_conv3d_weight_memory_format(
            copy.deepcopy(decoder), torch.channels_last_3d
        )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    before = thermal.sample()
    with torch.cuda.stream(stream):
        measure(source, decoder, models, b.generator, inputs)
    stream.synchronize()
    f.write(
        "complete.json",
        {"windows": 8, "thermal_us": thermal.verify(before, thermal.sample())},
    )


if __name__ == "__main__":
    main()
