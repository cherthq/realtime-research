"""Intervene on a single video MLP in one block, then remove the intervention.

The diagnostic evaluates both precisions and selects on GPU. It never serves
as the latency benchmark. Rerender ordinary static graphs to measure cost.
"""

import argparse
import json
import time
from contextlib import ExitStack
from functools import partial
from unittest.mock import patch

import fixed as f
import numpy as np
import torch
from inputs import cases
from phase1_sweep import pcm, shifted

from phase3 import thermal
from phase3.appearance import Calibrate
from phase3.bench import backend, render
from phase3.graphs import streaming, streaming_options
from phase3.regions import maps
from phase3.rollout import calibrate_exposure, open_portrait

from .precision import Blocks
from .sensitivity_design import ALL, NULL, PAIRED, SITES, score
from .studies import FOCUS_LAYERS


def gated(fn, plan, slot, x):
    clean = fn(x)
    approx = plan.run(x, "fast")
    if clean.shape != approx.shape or clean.dtype != approx.dtype:
        raise ValueError("Different MLP outputs")
    return torch.where(slot, approx, clean)


class Selector:
    def __init__(self, b):
        self.active = torch.zeros(48, dtype=torch.bool, device=b.device)
        self.prepared = Blocks(b.modules.transformer.velocity_model, FOCUS_LAYERS)

    def assign(self, layer):
        if layer not in SITES:
            raise ValueError("Unknown intervention")
        self.active.fill_(layer in (ALL, PAIRED))
        if layer >= 0:
            self.active[layer] = True

    def attach(self):
        with ExitStack() as context:
            for i, p in self.prepared.plans.items():
                block = self.prepared.model.transformer_blocks[i].ff
                fn = partial(gated, block.forward, p, self.active[i])
                context.enter_context(patch.object(block, "forward", fn))
            return context.pop_all()


def block(b, r, x, t):
    start = time.monotonic()
    y = np.concatenate([render(b, r, x, t + i, "speaking") for i in (0, 16)])
    if b.position != (f.START + t + 32) * f.FS:
        raise ValueError("Unmatched aggregate clock")
    video = b.previous[0].float().clone()
    noise = b.generator.get_state()
    time.sleep(max(0.0, 0.94 - (time.monotonic() - start)))
    return y, video, noise


def experiment(b, d, engine, switch, h, anchor, heads, controls):
    x = pcm(d)
    region = json.loads((f.ROOT.parent / "regions" / "regions.json").read_text())[
        d["who"]
    ]["region"]
    cell = maps(region)["mouthCue"]
    t = d["block"]
    support = 0
    # The endpoints of the instrument must reproduce both full trajectories.
    for layer, method in ((ALL, "fast"), (NULL, "joint")):
        record = controls[(d["key"], method)]
        if d["seed"] != record["seed"] or d["offset"] != record["offset"]:
            raise ValueError("Control seed changed")
        frames = []
        f.put(b, h)
        r = backend(b, "joint", engine, anchor, heads)
        switch.assign(layer)
        for start in range(0, 16 * len(record["ms"]), 32):
            if start == t:
                parent = r.cursor
            frames.append(block(b, r, x, start)[0])
            support += 1
        if (
            f.hasharr(np.concatenate(frames)) != record["full_sha"]
            or [f.hasharr(z) for z in b.previous] != record["latent_sha"]
            or f.hasharr(b.generator.get_state()) != record["noise_sha"]
        ):
            raise RuntimeError(f"Non-equivalent MLP gate at {method}")

    # Use the BF16 history. Holding two clean/dirty pairs is small.
    def intervene(layer):
        r.restore(parent)
        switch.assign(layer)
        first = block(b, r, x, t)
        if layer != PAIRED:
            switch.assign(NULL)
        second = block(b, r, x, t + 32)
        return first, second

    baseline = intervene(NULL)
    for layer in SITES:
        effects = intervene(layer)
        for horizon, ((target, z, noise), (y, current, draw)) in enumerate(
            zip(baseline, effects, strict=True)
        ):
            if not torch.equal(noise, draw):
                raise ValueError("Innovation changed")
            measures = score(target, y, cell)
            measures["latent"] = float((current - z).norm() / z.norm())
            if layer == NULL and any(measures.values()):
                raise RuntimeError("Rollback drifted")
            f.append(
                "response.jsonl",
                {
                    "key": d["key"],
                    "start": t,
                    "layer": layer,
                    "horizon": horizon,
                    **measures,
                },
            )
        if layer % 10 == 0 or layer < 0:
            print(d["key"], layer, f.check_temp(), flush=True)
    switch.assign(NULL)
    return support + 2 * (len(SITES) + 1)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    streaming_options(p)
    args = p.parse_args()
    if args.cue_cache or not args.freeze_text or (f.WIDTH, f.HEIGHT) != (512, 384):
        raise ValueError("Requires the paired precision setting")
    original = f.ROOT.parent / "precision"
    if not (original / "complete.json").exists():
        raise RuntimeError("Missing precision endpoints")
    controls = {
        (x["key"], x["method"]): x
        for x in (
            json.loads(a) for a in (original / "clips.jsonl").read_text().splitlines()
        )
        if x["shift"] == 0 and x["method"] in ("fast", "joint")
    }
    f.write("protocol.json", {"sites": SITES, "seed_offset": 30001, **vars(args)})
    b = f.start()
    total = 0
    g = streaming(args)
    with f.sampler(b, 2):
        for source in cases():
            d = shifted(source, 0)
            d["seed"] += 30001
            c = Calibrate()
            with b.modules.video_decoder.conv_norm_out.register_forward_hook(c.observe):
                h, ref = open_portrait(b, d["who"], d["seed"])
            heads = {
                "joint": calibrate_exposure(
                    d["who"], ref, b.device, tracked=False, joint=True
                )
            }
            if not total:
                switch = Selector(b)
                with switch.attach():
                    g.prime(b, reclaim=True)
                before = thermal.sample()
            total += experiment(b, d, g, switch, h, c.anchor, heads, controls)
            thermal.verify(before, thermal.sample())
    if g.stats()["replays"] != total * 4 or g.stats()["eager"]:
        raise ValueError("Missing graph calls")
    f.write(
        "complete.json",
        {
            "thermal_us": thermal.verify(before, thermal.sample()),
            "rows": len(cases()) * len(SITES) * 2,
            "controls": len(controls),
            "blocks": total,
            **g.stats(),
            "release": False,
        },
    )


if __name__ == "__main__":
    main()
