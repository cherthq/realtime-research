"""Wall-clock replay without rest between blocks. No publication, no caller."""

import argparse
import hashlib
import sys
import time

import numpy as np

SIZES = {"paced512": (512, 384), "paced640": (640, 480), "paced768": (768, 512)}
TICKS = 2048
STEP = 16
PERIOD = 40 * STEP
LOOP = 192
CHECK = 160


def due(index, elapsed):
    if not 0 <= index < TICKS // STEP or not np.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Bad request index or clock")
    return max(0.0, index * PERIOD - elapsed)


def tile(source, fs):
    count = LOOP * fs
    if len(source) < count or source.ndim != 1 or source.dtype != np.int16:
        raise ValueError("Expected 192 complete recorded or padded ticks")
    return np.resize(source[:count], (TICKS + 7) * fs)


def run(args):
    import fixed as f
    import torch
    from inputs import cases
    from phase1_sweep import pcm, shifted

    from phase3 import thermal
    from phase3.appearance import Calibrate
    from phase3.bench import backend, capture, render

    from .combined import Wide

    size = SIZES[args.job]
    if (
        (f.WIDTH, f.HEIGHT) != size
        or not args.freeze_text
        or args.cue_cache
        or args.swap_cues
    ):
        raise ValueError("Invalid geometry or speech control")
    b = f.start()
    exp = Wide(False, f.WIDTH)
    exp.paper_grid = f.HEIGHT == 512
    d = shifted(cases()[0], 3)
    d["seed"] += 51889
    b.seed = d["seed"]
    x = tile(pcm(d), f.FS)

    def fresh():
        f.put(b, h)
        runner = backend(b, exp.renderer, exp.stage("released"), anchor.anchor, {})
        exp.configure(runner, "released")
        return runner

    with f.sampler(b, 2):
        anchor = Calibrate()
        with b.modules.video_decoder.conv_norm_out.register_forward_hook(
            anchor.observe
        ):
            h = f.fresh(b, d["who"], d["seed"])
        _, prime = f.timed(exp.prime, b, args)
        capture(b, d, fresh(), "released", 1, True)
        runner = fresh()
        time.sleep(5.4)
        torch.cuda.synchronize()
        f.check_temp()
        before = thermal.sample()
        sha = hashlib.sha256()
        counter = before
        records = []
        torch.cuda.reset_peak_memory_stats()
        origin = time.monotonic()
        for i, tick in enumerate(range(0, TICKS, STEP)):
            # Target the original clock even after a late call.
            gap = due(i, (time.monotonic() - origin) * 1000)
            if gap:
                time.sleep(gap / 1000)
            begin = time.monotonic()
            image, ms = f.timed(render, b, runner, x, tick, "speaking", "released")
            done = time.monotonic()
            if image.dtype != np.uint8 or image.shape != (STEP, f.HEIGHT, f.WIDTH, 3):
                raise ValueError("RGB output did not match the requested geometry")
            if tick < CHECK:
                sha.update(image.tobytes())
            records.append(
                {
                    "tick": tick,
                    "start": (begin - origin) * 1000,
                    "end": (done - origin) * 1000,
                    "service": ms,
                }
            )
            if (i + 1) % 16 == 0:
                counter = thermal.sample()
                if counter != before:
                    break
                print(
                    tick + STEP,
                    round((done - origin) * 1000),
                    f.check_temp(),
                    flush=True,
                )
        if counter == before:
            if b.position != (f.START + TICKS) * f.FS:
                raise ValueError("Unexpected renderer position")
            thermal.verify(before, counter)
        for row in records:
            f.append("deadlines.jsonl", row)
        f.write(
            "complete.json",
            {
                "job": args.job,
                "size": size,
                "key": d["key"],
                "shift": d["shift"],
                "seed": d["seed"],
                "offset": d["offset"],
                "observed": len(records),
                "pcm": f.hasharr(x),
                "checksum": sha.hexdigest(),
                "thermal_us": {k: counter[k] - before[k] for k in counter},
                "prime": prime,
                "peak": torch.cuda.max_memory_allocated(),
                "graph": exp.engine.stats(),
                "work": exp.verify(),
            },
        )


def main():
    from realtime import geometry

    if "fixed" in sys.modules or "realtime.contracts" in sys.modules:
        raise RuntimeError("Geometry must precede worker import")
    head = argparse.ArgumentParser(add_help=False)
    head.add_argument("job", choices=SIZES)
    first, _ = head.parse_known_args()
    geometry.WIDTH, geometry.HEIGHT = SIZES[first.job]

    import torch

    from phase3.graphs import streaming_options

    p = argparse.ArgumentParser(description=__doc__, parents=[head])
    streaming_options(p)
    args = p.parse_args()
    with torch.inference_mode():
        run(args)


if __name__ == "__main__":
    main()
