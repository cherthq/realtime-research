"""Exercise the actual cancellation timer under injected Python GC pauses.

Run in a fresh CPU-only process with the same playback imports, without loading
weights or a voice session. This demonstrates sensitivity, not event frequency.
"""

import asyncio
import gc
import json
import random
import time

from .timing import CutClock


async def sample(mode):
    if mode not in {"normal", "young", "full", "before"}:
        raise ValueError("Unknown collection condition")
    costs = []

    def collect(generation):
        t = time.monotonic()
        gc.collect(generation)
        costs.append(1000 * (time.monotonic() - t))

    if mode == "before":
        collect(2)
    clock = CutClock()
    start = time.monotonic()
    clock.audible_at(start)
    if mode in {"young", "full"}:
        asyncio.get_running_loop().call_later(
            0.025, collect, 0 if mode == "young" else 2
        )
    if not await clock.cut_before(start + 1, 35):
        raise ValueError("Cut did not fire")
    late = 1000 * (time.monotonic() - start) - 35
    if len(costs) != int(mode != "normal"):
        raise ValueError("Collection was not observed")
    return {
        "mode": mode,
        "cut_late_ms": late,
        "collection_ms": sum(costs),
        "before_ms": sum(costs) if mode == "before" else 0,
    }


async def main(folder):
    rng = random.Random(1412)
    n = 0
    with (folder / "clock.jsonl").open("x") as dest:
        for trial in range(8):
            modes = ["normal", "young", "full", "before"]
            rng.shuffle(modes)
            for mode in modes:
                row = await sample(mode)
                print(json.dumps(dict(trial=trial, **row)), file=dest)
                n += 1
    (folder / "complete.json").write_text(json.dumps({"attempts": n}))


if __name__ == "__main__":
    import os

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Use the CPU-only clock job")
    # Match the large module graph. Do not initialize a renderer or an agent.
    import renderer
    import torch
    from gpt_live_trial.agent import LiveAgent
    from inputs import ROOT

    assert renderer.Renderer and LiveAgent and not torch.cuda.is_initialized()
    asyncio.run(main(ROOT))
    assert not torch.cuda.is_initialized()
