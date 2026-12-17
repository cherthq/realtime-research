"""Frozen portrait KV ablation. Render the common prefix only once."""

import argparse
import random
import time

import fixed as f
import numpy as np
import torch

from phase3 import thermal
from phase3.appearance import Calibrate
from phase3.engine import Renderer
from phase3.graphs import streaming, streaming_options
from phase3.rollout import calibrate_exposure, open_portrait, packet, waveform

from .fixed_anchor import GAIN, LAYERS, METHODS, FixedAnchor, QuietBank

PEOPLE = (
    "call06",
    "call03",
    "call09",
    "call04",
    "call07",
    "call02",
    "call08",
    "call10",
)
SEED = 448712
N = 24
COMMON = 4


def collect(b):
    recorder = QuietBank()
    r = Renderer(b)
    r.engine.enhance = recorder
    r.render(np.zeros(f.FS * 23, np.int16), 2, "quiet")
    return recorder


def render(r, x, i, method, graph, parent):
    r.restore(parent)
    r.engine = graph
    front, a = packet(r, x, 32 * i, "cue")
    back, c = packet(r, x, 32 * i + 16, "cue")
    if r.cursor.position != (f.START + 32 * (i + 1)) * f.FS or r.cursor.kv:
        raise ValueError("Partial block after committed pair")
    frames = np.concatenate([front[::4], back[::4]])
    return frames, {
        "method": method,
        "i": i,
        "sha": f.hasharr(frames),
        "front": a,
        "back": c,
        "noise": f.hasharr(r.b.generator.get_state()),
        "latent": f.hasharr(r.b.previous[0]),
        "silence": N // 3 <= i < N // 2,
    }


def mark(rows, who, i, method, frames, meta):
    file = f.ROOT / f"{who}-{method}-{i}.npy"
    if method != "joint" and i < COMMON:
        file.hardlink_to(f.ROOT / f"{who}-joint-{i}.npy")
    else:
        np.save(file, frames, allow_pickle=False)
    f.append("blocks.jsonl", dict(meta, portrait=who, method=method, shared=i < COMMON))
    rows.append(meta["noise"])


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    streaming_options(p)
    args = p.parse_args()
    if f.WIDTH != 512 or not args.cue_cache or args.reuse_history != "single":
        p.error("Expected the packed 512 renderer with automatic cues")
    x = waveform(N)
    rng = random.Random(SEED)
    f.write(
        "protocol.json",
        {
            **vars(args),
            "pcm": f.hasharr(x),
            "blocks": N,
            "portraits": PEOPLE,
            "arms": METHODS,
            "common": COMMON,
            "seed": SEED,
            "cue_policy": "automatic",
            "layers": LAYERS,
            "gain": GAIN,
        },
    )
    b = f.start()
    control, trial = streaming(args), streaming(args)
    memory = FixedAnchor(b.device)
    trial.enhance = memory
    count = 0
    with f.sampler(b, 2):
        for j, person in enumerate(PEOPLE):
            cal = Calibrate()
            with b.modules.video_decoder.conv_norm_out.register_forward_hook(
                cal.observe
            ):
                h, initial = open_portrait(b, person, SEED + j)
            np.save(f.ROOT / (person + ".npy"), initial, allow_pickle=False)
            exposure = calibrate_exposure(person, initial, b.device, joint=True)
            bank, cost = f.timed(collect, b)
            f.put(b, h)
            _, staging = f.timed(memory.stage, bank)
            digest = [f.hasharr(t) for pair in memory.pairs.values() for t in pair]
            del bank
            if not j:
                control.prime(b, reclaim=True)
                trial.prime(b, reclaim=True, text_owner=control)
                before = thermal.sample()
            f.put(b, h)
            r = Renderer(
                b,
                engine=control,
                gain=1.0,
                appearance=cal.anchor.hook("balance"),
                exposure=exposure,
            )
            parent = r.cursor
            # Replay the first block with gains zero under both compiled paths.
            check = render(r, x, 0, "joint", trial, parent)[1]
            cursors = dict.fromkeys(METHODS, parent)
            for i in range(N):
                time.sleep(0.52)
                if i % 6 == 0:
                    print(person, i, f.check_temp(), flush=True)
                    thermal.verify(before, thermal.sample())
                order = list(METHODS)
                rng.shuffle(order)
                noises = []
                for method in ["joint"] if i < COMMON else order:
                    memory.select(method)
                    graph = control if method == "joint" else trial
                    frames, row = render(r, x, i, method, graph, cursors[method])
                    if not i and any(
                        check[k] != row[k] for k in ("sha", "latent", "noise")
                    ):
                        raise ValueError("Zero residual changed the control")
                    if not f.exact(h[4], b.sink):
                        raise ValueError("Portrait state changed")
                    for owner in METHODS if i < COMMON else [method]:
                        cursors[owner] = r.cursor
                        mark(noises, person, i, owner, frames, row)
                        count += 1
                if len(set(noises)) != 1:
                    raise ValueError("Different innovations")
            if digest != [f.hasharr(t) for pair in memory.pairs.values() for t in pair]:
                raise ValueError("The silent bank changed")
            f.append(
                "guards.jsonl",
                {
                    "portrait": person,
                    "initial": f.hasharr(initial),
                    "proof": check["sha"],
                    "anchors": digest,
                    "ms": cost,
                    "stage": staging,
                    "bytes": memory.size,
                },
            )
        change = thermal.verify(before, thermal.sample())
    f.write(
        "complete.json",
        {
            "n": count,
            "thermal_us": change,
            "control": control.stats(),
            "trial": trial.stats(),
            "allocated": torch.cuda.max_memory_allocated(),
            "reserved": torch.cuda.max_memory_reserved(),
            "release": False,
        },
    )


if __name__ == "__main__":
    main()
