"""Paired reference-only cache study. No live prompt or saved sensor input."""

import random
import time
from pathlib import Path

import fixed as f
import numpy as np
import torch
from inputs import cases, digest
from phase1_sweep import shifted

from . import thermal
from .appearance import Calibrate
from .bench import capture
from .engine import Renderer
from .graphs import GraphEngine
from .pixels import PixelFusion
from .reference_bank import ARMS, FixedFirst, build
from .rms import ExactNorm

SHIFTS = (0, 8, 16, 24)
CONTROL = "balance"


class Cached(FixedFirst, GraphEngine):
    pass


def compatible(model, a, b):
    """One identical silent input reconstructed with and without reference reuse."""
    h = f.take(model)
    y = []
    try:
        for engine in (a, b):
            f.put(model, h)
            r = Renderer(model, engine=engine)
            frames = r.render(np.zeros(f.FS * 23, dtype=np.int16), 1, "speaking")
            image = frames.astype(np.int16)
            shape = r.cursor.latents[0].clone().float()
            k, v = r.cursor.kv[(0, 0)]
            y.append((image, shape, k, v))
        delta = np.abs(y[0][0] - y[1][0])
        mse = (y[0][1] - y[1][1]).square().mean()
        equal = all(torch.equal(x, z) for x, z in zip(y[0][2:], y[1][2:], strict=True))
        first_rel = max(
            float((x.float() - z.float()).norm() / x.float().norm().clamp_min(1e-6))
            for x, z in zip(y[0][2:], y[1][2:], strict=True)
        )
        return {
            "same_first": equal,
            "relative": first_rel,
            "mae": float(delta.mean()),
            "peak": int(delta.max()),
            "rmse": float(mse.sqrt().item()),
        }
    finally:
        f.put(model, h)


@torch.inference_mode()
def main():
    which = cases()
    methods = [CONTROL, *ARMS]
    rng = random.Random(731)
    f.write(
        "protocol.json",
        {
            "methods": methods,
            "cases": [0, 1],
            "shifts": list(SHIFTS),
            "seed": 731,
            "width": f.WIDTH,
            "height": f.HEIGHT,
            "period_ms": 1280,
            "sources": {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        },
    )
    b = f.start()
    norm = ExactNorm(rotate=True)
    pixels = PixelFusion()
    options = {
        "norm": norm,
        "freeze_text": True,
        "normalized_text": True,
        "shared": True,
        "workspace": True,
    }
    base = GraphEngine(**options)
    reused = Cached(**options)
    n = 0
    with f.sampler(b, 2):
        for index, record in enumerate(which[:2]):
            c = Calibrate()
            with b.modules.video_decoder.conv_norm_out.register_forward_hook(c.observe):
                h = f.fresh(b, record["who"], record["seed"])
            sources = {}
            for method in ARMS:
                state, ms = f.timed(build, b, method)
                sources[method] = state
                if (
                    not torch.equal(b.generator.get_state(), h[2])
                    or not f.exact(b.sink, h[4])
                    or not f.exact(b.previous, h[5])
                ):
                    raise ValueError("Prefill leaked into sampler")
                f.append(
                    "build.jsonl",
                    {
                        "key": record["key"],
                        "method": method,
                        "ms": ms,
                        "bytes": state.size,
                    },
                )
            reused.stage(b, sources["ambient"])
            if not index:
                for model in (base, reused):
                    _, ms = f.timed(model.prime, b)
                    print("prime", type(model).__name__, ms, flush=True)
            first = compatible(b, base, reused)
            f.append("first.jsonl", {"key": record["key"], **first})
            print("first", record["key"], first, flush=True)
            if not (
                first["relative"] <= 0.001
                and first["mae"] <= 2
                and first["rmse"] <= 0.1
            ):
                raise ValueError("Anchor failed the identical silent case")
            for shift in SHIFTS:
                d = shifted(record, shift)
                end = (
                    224
                    if shift == 0 and not d["warnings"]
                    else ((d["offset"] + d["restart"] + 26) // 32 + 1) * 32
                )
                for warm in [True, False] if shift == 0 else [False]:
                    order = methods.copy()
                    rng.shuffle(order)
                    for method in order:
                        engine = base if method == CONTROL else reused
                        f.put(b, h)
                        if engine is reused:
                            _, ms = f.timed(engine.stage, b, sources[method])
                            f.append(
                                "stage.jsonl",
                                {
                                    "key": d["key"],
                                    "shift": shift,
                                    "method": method,
                                    "ms": ms,
                                    "warm": warm,
                                },
                            )
                        if not n and not warm:
                            before = thermal.sample()
                        time.sleep(1.0)
                        times = capture(
                            b,
                            d,
                            Renderer(
                                b,
                                engine=engine,
                                gain=1.0,
                                fade=5,
                                appearance=c.anchor.hook("balance"),
                            ),
                            method,
                            1 if warm else end // 32,
                            warm,
                            pixels=pixels,
                            period_ms=1280,
                            keep_full=True,
                        )
                        if not warm:
                            n += 1
                            print(
                                n,
                                d["key"],
                                shift,
                                method,
                                round(sum(times) * 32 / end),
                                f.check_temp(),
                                flush=True,
                            )
            del sources, state
    f.write(
        "complete.json",
        {
            "clips": n,
            "release": False,
            "thermal_us": thermal.verify(before, thermal.sample()),
            "base": base.stats(),
            "anchor": reused.stats(),
        },
    )


if __name__ == "__main__":
    main()
