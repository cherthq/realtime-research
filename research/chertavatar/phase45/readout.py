"""Paired decoder ablations on the *same* live generation, with a clean passthrough.

This mode records quality only. It has multiple decodes per packet. Time a
single selected policy separately, never by dividing the elapsed wall time.
"""

import argparse
import json
import random
import time

import fixed as f
import numpy as np
import torch

from phase3 import thermal
from phase3.engine import Renderer
from phase3.lip_attention import location
from phase3.rollout import open_portrait
from phase4.deferred import install
from phase4.harmonic import mask

from .baseline import digest, engine, pose, solver
from .motion import RULES, opening
from .sequence import signal
from .sway import METHODS, DisplayMemory


class Single(DisplayMemory, Renderer):
    """Time one selected rule, with histories and audio left alone."""

    def __init__(self, b, g, portrait, name):
        super().__init__(b, engine=g, trim=False)
        if name not in RULES and name not in METHODS:
            raise ValueError("Unknown motion rule")
        self.mask = torch.as_tensor(mask(location(portrait))[..., 0], device=b.device)
        self.name = name
        self.initial = None

    def decode_window(self, decoder, z, start, end, *args, **kw):
        if (start, end) not in ((0, 16), (0, 32), (16, 32)):
            raise ValueError("Wrong clock")
        if (
            self.name in RULES
            and RULES[self.name][0] in ("anchor", "swing")
            and self.initial is None
        ):
            if start != 0:
                raise ValueError("Expected a cold opening")
            self.initial = opening(z)
        revised = self.filter(z, start, self.name)
        return super().decode_window(decoder, revised, start, end, *args, **kw)


class Tap(DisplayMemory, Renderer):
    def decode_window(self, decoder, z, start, end, *args, **kw):
        if (
            self.trim
            or self.support
            or self.weights is not None
            or self.ends
            or self.result
        ):
            raise ValueError("Expect unmodified full decoder")
        if (start, end) not in ((0, 16), (0, 32), (16, 32)):
            raise ValueError("Need the 16-tick publication schedule")
        gen = kw["generator"]
        initial = gen.get_state().clone()
        old = z.clone()
        if self.initial is None:
            if start != 0:
                raise ValueError("Missing first prefix")
            self.initial = opening(z)
        native = super().decode_window
        for arm in [*self.order, "plain"]:
            y = self.filter(z, start, arm)
            (image,) = native(decoder, y, start, end, *args, **kw)
            if (
                image.shape[0] < 32
                or image.shape[1:] != (384, 512, 3)
                or image.dtype != torch.uint8
            ):
                raise ValueError("Changed decoder output")
            if not torch.equal(initial, gen.get_state()):
                raise ValueError("Unexpected decoder RNG")
            self.result[arm] = (
                image[-32:][start : start + 16].contiguous().cpu().numpy()
            )
        if not torch.equal(z, old):
            raise ValueError("Changed motion history")
        yield image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--portraits", default="call02,call07")
    parser.add_argument("--seed", type=int, default=921401)
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--verify", default="rawfour01")
    parser.add_argument("--blocks", type=int, default=24)
    parser.add_argument("--cool", type=float, default=0.49, help="Between packets")
    parser.add_argument(
        "--arms", nargs="+", choices=[*RULES, *METHODS], default=list(RULES)[1:10]
    )
    a = parser.parse_args()
    people = a.portraits.split(",")
    if len(set(a.arms)) != len(a.arms) or "plain" in a.arms:
        raise ValueError("Control is automatic")
    prior = f.ROOT.parent / a.verify
    table = {
        (r["portrait"], r["i"]): r
        for r in map(json.loads, (prior / "blocks.jsonl").read_text().splitlines())
        if r["method"] == "fast"
    }
    cond = json.loads((prior / "protocol.json").read_text())
    x = signal(a.blocks, a.mixed)
    if (
        not (prior / "complete.json").is_file()
        or cond["seed"] != a.seed
        or cond["steps"] != 4
        or cond["pcm"] != f.hasharr(x)
    ):
        raise ValueError("Missing source control")
    f.write(
        "protocol.json", dict(**vars(a), steps=4, pcm=f.hasharr(x), multi_decode=True)
    )
    rng = random.Random(4561)
    b = f.start()
    count = 0
    with torch.inference_mode(), solver(b, 4):
        open_portrait(b, "call02", a.seed)
        g = engine(b, serial=True)
        install(g)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before = thermal.sample()
        for who in people:
            seed = a.seed + int(who[-2:]) - 1
            _, initial, _ = pose(b, who, seed)
            np.save(f.ROOT / (who + ".npy"), initial, allow_pickle=False)
            f.append(
                "guards.jsonl",
                {"portrait": who, "seed": seed, "initial": f.hasharr(initial)},
            )
            r = Tap(b, engine=g, trim=False)
            r.mask = torch.as_tensor(mask(location(who))[..., 0], device=b.device)
            r.order = list(a.arms)
            r.initial = None
            for i in range(a.blocks):
                pairs = []
                for j in [0, 16]:
                    r.result = {}
                    rng.shuffle(r.order)
                    t = (32 * i + j) * f.FS
                    ref = r.render(x[t : t + 23 * f.FS], 2, None)
                    if not np.array_equal(ref, r.result["plain"]):
                        raise RuntimeError("Tap did not match the published image")
                    pairs.append(r.result)
                    if a.cool:
                        time.sleep(a.cool)
                state = digest(r.cursor.state)
                control = table[who, i]
                if state != control["state"]:
                    raise ValueError("Control state changed")
                for name in pairs[0]:
                    y = np.concatenate([p[name] for p in pairs])
                    sha = f.hasharr(y)
                    if name == "plain" and sha != control["sha"]:
                        raise ValueError("Control pixels changed")
                    f.append(
                        "blocks.jsonl",
                        {
                            "portrait": who,
                            "i": i,
                            "method": name,
                            "sha": sha,
                            "state": state,
                        },
                    )
                    np.save(f.ROOT / f"{who}-{name}-{i}.npy", y, allow_pickle=False)
                    count += 1
                if i % 4 == 0:
                    thermal.verify(before, thermal.sample())
                    print(who, i, count)
        thermal.verify(before, thermal.sample())
        f.write(
            "complete.json",
            {
                "samples": count,
                "exact": count // (1 + len(a.arms)),
                "peak": torch.cuda.max_memory_allocated(),
                "reserved": torch.cuda.max_memory_reserved(),
            },
        )


if __name__ == "__main__":
    main()
