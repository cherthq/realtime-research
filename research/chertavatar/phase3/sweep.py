"""Evaluate alternate VAE tails without rerunning the diffusion process.

Since only the last layers and the first few ticks are changed, the
feature at the end of a packet is identical across arms. Time the group
as a unit. Standalone latency needs a separate bench.
"""

import argparse

import fixed as f
import numpy as np
import torch
from inputs import cases
from phase1_sweep import pcm, record, shifted

from .boundary import curve, shift, split_shift
from .engine import Renderer
from .graphs import GraphEngine

VARIANTS = {
    "match": 5,
    "long": 9,
    "medium": 7,
    "band": 9,
    "motion": 9,
    "base": 0,
    "block": 7,
}


class Sweep(Renderer):
    def __init__(self, b, engine):
        super().__init__(b, engine=engine, gain=1.0)
        self.variants = {}
        self.spans = {
            n: torch.as_tensor(curve(n), device=b.device, dtype=b.dtype).view(
                1, 1, -1, 1, 1
            )
            for n in (3, 5, 7, 9)
        }

    def adjust(self, prior, features, decoder):
        from ltx_core.model.video_vae.ops import unpatchify

        # The last convolution still has the regular decoder crop hook.
        # Its output contains exactly this transaction, including a paired
        # idle suffix if requested. None of this changes denoising history.
        for name, span in VARIANTS.items():
            x = features.clone()
            if name in ("motion", "band"):
                split_shift(prior, x, self.spans[3], self.spans[span], name)
            elif span and (name != "block" or not len(self.cursor.pcm)):
                shift(prior, x, self.spans[span])
            assert torch.equal(x[:, :, 16:], features[:, :, 16:])
            y = decoder.conv_act(decoder.conv_norm_out.forward(x))
            y = decoder.conv_out(y, causal=False)
            y = unpatchify(y, patch_size_hw=decoder.patch_size, patch_size_t=1)
            pixels = (((y[0, :, :16] + 1.0) / 2.0).clamp(0.0, 1.0) * 255.0).to(
                torch.uint8
            )
            self.variants[name] = pixels.permute(1, 2, 3, 0).contiguous()
        super().adjust(prior, features, decoder)

    def sample(self, obs):
        self.variants = {}
        rgb = self.render(obs, 2, "speaking")
        if not self.variants:
            return {n: rgb for n in VARIANTS}
        result = {n: v.cpu().numpy() for n, v in self.variants.items()}
        if not np.array_equal(result["match"], rgb):
            raise ArithmeticError("Sweep and actual published crop differ")
        return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fused-rms", action="store_true")
    p.add_argument("--cases", nargs="+", type=int, default=[0, 1])
    p.add_argument("--shifts", nargs="+", type=int, default=[0, 16])
    args = p.parse_args()
    f.write(
        "protocol.json", {**vars(args), "methods": list(VARIANTS), "kind": "shared"}
    )
    b = f.start()
    norm = None
    if args.fused_rms:
        from .rms import ExactNorm

        norm = ExactNorm()
    engine = GraphEngine(norm=norm)
    count = 0
    rows = cases()
    with f.sampler(b, 2):
        for i in args.cases:
            d = rows[i]
            h = f.fresh(b, d["who"], d["seed"])
            if not count:
                engine.prime(b)
            for lag in args.shifts:
                d = shifted(rows[i], lag)
                x = pcm(d)
                end = ((d["offset"] + d["restart"] + 26) // 32 + 1) * 32
                f.put(b, h)
                render = Sweep(b, engine)
                timings = []
                result = {v: [] for v in VARIANTS}
                for pos in range(0, end, 16):
                    variants, ms = f.timed(
                        render.sample, x[pos * f.FS : (pos + 23) * f.FS].copy()
                    )
                    for n, val in variants.items():
                        result[n].append(val)
                    timings.append(ms)
                for k, frames in result.items():
                    y = np.concatenate(frames)
                    record(
                        d,
                        k,
                        y,
                        [],
                        first_ticks=23,
                        full_sha=f.hasharr(y),
                        noise_sha=f.hasharr(b.generator.get_state()),
                    )
                    count += 1
                f.append(
                    "group_time.jsonl", {"key": d["key"], "shift": lag, "ms": timings}
                )
                print(count, d["key"], lag, f.check_temp())
    f.write("complete.json", {"clips": count})


if __name__ == "__main__":
    main()
