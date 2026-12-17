"""Fresh-process timing of one digest-checked 32-tick turnaround.

This script times existing methods. A worker is built once, never reused
across methods. One cold observation is deliberately not a tail statistic.
"""

import argparse
import json
import time
from functools import partial

SOURCES = {
    "open4": ("lineage4", "adaptive", 4),
    "open2": ("lineage2", "adaptive", 2),
    "open16": ("rollgate", "fixed", 2),
}
INTERVALS = ("imports", "load", "sampler", "portrait", "compile", "bind")
TRIALS = 4


def run():
    start = time.perf_counter()
    from phase3.graphs import streaming, streaming_options

    cli = argparse.ArgumentParser()
    streaming_options(cli)
    cli.add_argument("job", choices=tuple(SOURCES))
    opts = cli.parse_args()
    import fixed as f
    import numpy as np
    import torch
    from phase1_sweep import feed
    from research.chertavatar.phase2.bench import native

    from phase3 import thermal
    from phase3.appearance import Calibrate
    from phase3.engine import Renderer
    from phase3.rollout import calibrate_exposure, open_portrait, waveform

    from . import repeated
    from .face_trial import run_pair
    from .trajectory import roster

    source, method, steps = SOURCES[opts.job]
    split = source == "rollgate"
    people, n, seed = roster(source)
    who = people[0]
    x = waveform(n)
    baseline = f.ROOT.parent / source
    cfg = json.loads((baseline / "protocol.json").read_text())

    def first(filename):
        with (baseline / filename).open() as file:
            return next(
                v
                for v in map(json.loads, file)
                if v["portrait"] == who
                and v.get("method", method) == method
                and not v.get("i")
            )

    target, warm = first("blocks.jsonl"), first("guards.jsonl")
    if cfg["pcm"] != f.hasharr(x) or warm["seed"] != seed:
        raise ValueError("Different playback inputs")
    stamp = start
    stages = {}

    def mark(name):
        nonlocal stamp
        if name != "imports":
            torch.cuda.synchronize()
        now = time.perf_counter()
        stages[name] = (now - stamp) * 1000
        stamp = now

    mark("imports")
    b = f.start()
    mark("load")
    engine = streaming(opts) if split else None
    with torch.inference_mode(), f.sampler(b, steps):
        mark("sampler")
        if split:
            cal = Calibrate()
            with b.modules.video_decoder.conv_norm_out.register_forward_hook(
                cal.observe
            ):
                h, initial = open_portrait(b, who, seed, include_heldout=True)
            head = calibrate_exposure(who, initial, b.device, joint=True)
        else:
            h, initial = open_portrait(b, who, seed, include_heldout=True)
        mark("portrait")
        if split:
            repeated.prime(b, engine)
        mark("compile")
        if split:
            f.put(b, h)
            r = Renderer(
                b,
                engine=engine,
                gain=1.0,
                appearance=cal.anchor.hook("balance"),
                exposure=head,
            )
            origin, bank = r.cursor, repeated.Repeat(engine, who)
            r.render = partial(bank.render, r, r.render, "fixed")
        mark("bind")
        if f.hasharr(initial) != warm["initial"]:
            raise ValueError("Different initial history")
        before = thermal.sample()
        for i in range(TRIALS):
            t0 = time.perf_counter()
            if split:
                rgb, profile = run_pair(r, head, origin, x, 0)
                first_ms = profile["front"]
                total = first_ms + profile["back"]
            else:
                f.put(b, h)
                rgb, total = f.timed(native, b, feed(x, 0), "joint")
                first_ms = total
            torch.cuda.synchronize()
            wall = 1000 * (time.perf_counter() - t0)
            if (
                rgb.shape != (32, 384, 512, 3)
                or rgb.dtype != np.uint8
                or any(
                    f.hasharr(value) != target[key]
                    for key, value in [
                        ("sha", rgb),
                        ("noise", b.generator.get_state()),
                        ("latent", b.previous[0]),
                        ("sound", b.previous[1]),
                    ]
                )
            ):
                raise ValueError("Could not reproduce the long trial")
            f.append(
                "service.jsonl",
                {
                    "i": i,
                    "first": first_ms,
                    "total": total,
                    "wall": wall,
                    "sha": target["sha"],
                },
            )
            time.sleep(0.75)
        f.write(
            "complete.json",
            {
                "n": TRIALS,
                "job": opts.job,
                "source": source,
                "key": who,
                "seed": seed,
                "stages": stages,
                "thermal_us": thermal.verify(before, thermal.sample()),
                "release": False,
            },
        )


if __name__ == "__main__":
    run()
