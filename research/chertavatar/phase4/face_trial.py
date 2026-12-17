"""Randomized paired display heads on identical recurrent decoder states."""

import argparse
import json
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

from .face_color import FaceColor
from .face_policy import REPEAT, TRIALS, arms


def run_pair(r, head, state, x, i):
    r.restore(state)
    r.exposure = head
    a, left = packet(r, x, 32 * i, "cue")
    c, right = packet(r, x, 32 * i + 16, "cue")
    if r.cursor.position != (f.START + 32 * (i + 1)) * f.FS or r.cursor.kv:
        raise ValueError("Uncommitted trial")
    rgb = np.concatenate((a, c))
    if rgb.shape != (32, 384, 512, 3) or rgb.dtype != np.uint8:
        raise ValueError("Missing full-rate frames")
    return rgb, {
        "front": left,
        "back": right,
        "sha": f.hasharr(rgb),
        "noise": f.hasharr(r.b.generator.get_state()),
        "latent": f.hasharr(r.b.previous[0]),
        "sound": f.hasharr(r.b.previous[1]),
    }


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser()
    streaming_options(cli)
    cli.add_argument("study", choices=TRIALS)
    args = cli.parse_args()
    if f.WIDTH != 512 or not args.cue_cache or args.reuse_history != "single":
        cli.error("Use the packed dynamic 512 renderer")
    portraits, n, seed = TRIALS[args.study]
    modes = arms(args.study)
    x = waveform(n)
    rng = random.Random(seed)
    f.write(
        "protocol.json",
        {
            **vars(args),
            "portraits": portraits,
            "blocks": n,
            "seed": seed,
            "pcm": f.hasharr(x),
            "methods": modes,
        },
    )
    regions = json.loads((f.ROOT.parent / "regions/regions.json").read_text())
    b = f.start()
    graph = streaming(args)
    count = 0
    with f.sampler(b, 2):
        for j, person in enumerate(portraits):
            cal = Calibrate()
            with b.modules.video_decoder.conv_norm_out.register_forward_hook(
                cal.observe
            ):
                h, initial = open_portrait(b, person, seed + j, include_heldout=True)
            np.save(f.ROOT / (person + ".npy"), initial, allow_pickle=False)
            heads = {"fixed": calibrate_exposure(person, initial, b.device, joint=True)}
            heads[modes[1]] = FaceColor(
                torch.as_tensor(initial[-1:], device=b.device),
                regions[person]["region"],
                mode=modes[1],
            )
            if not j:
                graph.prime(b, reclaim=True)
                before = thermal.sample()
            f.put(b, h)
            r = Renderer(
                b,
                engine=graph,
                gain=1.0,
                appearance=cal.anchor.hook("balance"),
                exposure=heads["fixed"],
            )
            state = r.cursor
            check = {k: run_pair(r, v, state, x, 0)[1]["sha"] for k, v in heads.items()}
            f.append(
                "guards.jsonl",
                {
                    "portrait": person,
                    "initial": f.hasharr(initial),
                    "seed": seed + j,
                    "proof": check,
                },
            )
            for i in range(n):
                start = time.monotonic()
                order = list(modes)
                rng.shuffle(order)
                same = set()
                parent = None
                for rank, k in enumerate(order):
                    started = time.monotonic()
                    rgb, meta = run_pair(r, heads[k], state, x, i)
                    if not i and meta["sha"] != check[k]:
                        raise ValueError("Warmup changed the paired trajectory")
                    if not f.exact(h[4], b.sink):
                        raise ValueError("Changed the portrait")
                    if k == "fixed":
                        parent = r.cursor
                    same.add((meta["noise"], meta["latent"], meta["sound"]))
                    np.save(f.ROOT / f"{person}-{k}-{i}.npy", rgb, allow_pickle=False)
                    f.append(
                        "blocks.jsonl",
                        {
                            "portrait": person,
                            "method": k,
                            "i": i,
                            "rank": rank,
                            "silence": n // 3 <= i < n // 2,
                            **meta,
                        },
                    )
                    count += 1
                    if args.study in REPEAT or args.study == "newtint":
                        time.sleep(max(0, 1.03 - (time.monotonic() - started)))
                if len(same) != 1 or parent is None:
                    raise ValueError("Display changed the recurrent state")
                state = parent
                if i % 12 == 0:
                    thermal.verify(before, thermal.sample())
                    print(
                        person,
                        i,
                        round(time.monotonic() - start, 3),
                        f.check_temp(),
                        flush=True,
                    )
                time.sleep(max(0, 1.28 - (time.monotonic() - start)))
    f.write(
        "complete.json",
        {
            "n": count,
            "thermal_us": thermal.verify(before, thermal.sample()),
            "graphs": graph.stats(),
            "allocated": torch.cuda.max_memory_allocated(),
            "reserved": torch.cuda.max_memory_reserved(),
            "release": False,
        },
    )


if __name__ == "__main__":
    main()
