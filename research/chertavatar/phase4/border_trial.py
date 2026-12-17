"""Separate decoder and end-to-end costs. Replay identical tensors in shuffled order."""

import argparse
import random
import time
from contextlib import nullcontext

import fixed as f
import torch

from phase3 import oracle, thermal
from phase3.pixels import PixelFusion

from . import border, decoder_paths

METHODS = ("base", "pixels", "fused", "last")
SAMPLES = 3


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify-only", action="store_true")
    args = cli.parse_args()
    groups, data, prior = decoder_paths.inputs()
    fn = border.launch()
    if args.verify_only:
        return
    b = f.start()
    decoder = b.modules.video_decoder
    before = thermal.sample()
    processors = {
        "base": None,
        "pixels": PixelFusion(),
        "fused": border.Borders(decoder, fn, channel=False),
        "last": border.Borders(decoder, fn, channel=True),
    }
    f.write("protocol.json", {"groups": groups, "samples": SAMPLES, "methods": METHODS})
    rng = random.Random(774029)
    count = 0
    for who, path in data.items():
        seq = decoder_paths.to_device(path, b.device)
        seed, _, rgb = prior[who]
        g = torch.Generator(device=b.device).manual_seed(seed)

        def run(method, seq=seq, g=g):
            v = processors[method]
            with v.install(decoder) if v else nullcontext():
                return oracle.replay(seq, decoder, g, b.dtype, "window")

        check = run("base")
        if f.hasharr(check) != rgb["window"]:
            raise ValueError("Decoder baseline changed")
        for it in range(-1, SAMPLES):
            order = list(METHODS)
            rng.shuffle(order)
            for rank, method in enumerate(order):
                # Each timed pass decodes a complete clip. Let the board cool
                # equally between methods. Reject the run if either counter moves.
                time.sleep(1.2)
                y, ms = f.timed(run, method)
                if y.shape != check.shape or y.dtype != torch.uint8:
                    raise ValueError("Wrong output size")
                if it < 0:
                    continue
                err = (check.short() - y.short()).abs()
                record = {
                    "key": who,
                    "i": it,
                    "rank": rank,
                    "method": method,
                    "ms": ms,
                    "mismatch": int(err.count_nonzero()),
                    "peak": int(err.max()),
                    "absolute": float(err.float().mean()),
                    "sha": f.hasharr(y),
                }
                f.append("times.jsonl", record)
                count += 1
                if it == 0:
                    print(who, method, ms, record["mismatch"], flush=True)
            thermal.verify(before, thermal.sample())
            f.check_temp()
    stats = {}
    for k, item in processors.items():
        if item:
            stats[k] = item.summary()
    f.write(
        "complete.json",
        {
            "rows": count,
            "thermal_us": thermal.verify(before, thermal.sample()),
            "stats": stats,
            "release": False,
        },
    )


if __name__ == "__main__":
    main()
