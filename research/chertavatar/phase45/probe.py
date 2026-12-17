"""Replay observed boundaries and record clean latent changes before decoding.

This is an offline instrument. No controller can use the measured RGB here
during that block, and neither its cost nor the forced resets are compared
to a serving run. A validated restore must reproduce every RGB byte first.
"""

import argparse
import json
import time
from contextlib import contextmanager
from unittest.mock import patch

import fixed as f
import numpy as np
import torch

from phase3 import thermal
from phase4.deferred import install

from .baseline import engine, measure, pose, solver
from .boundary import restore
from .horizon import audio
from .intervals import write


def order(z):
    if tuple(z.shape) != (1, 128, 4, 12, 16):
        raise ValueError("Unexpected latent grid")
    return z[0].permute(1, 2, 3, 0).reshape(4, 192, 128).float()


def data(history, pred, anchor):
    """Fit no neural network. Report DC, AC, local and temporal statistics."""
    x = pred.float()
    first = anchor.mean(0, keepdim=True)
    prev = history[-1:]
    prior = torch.cat((prev, x[:-1]), dim=0)

    def size(x):
        return x.square().mean((1, 2)).sqrt()

    def dc(x):
        return size(x.mean(1, keepdim=True))

    def centered(x):
        return x - x.mean(1, keepdim=True)

    def amp(x, y):
        a, b = centered(x), centered(y)
        return (a * b).mean((1, 2)) / b.square().mean((1, 2)).clamp_min(1e-10)

    return {
        "dc": dc(x - first),
        "local": dc(x - prior),
        "separate": dc(x - prev),
        "d": size(x - first),
        "short": size(x - prior),
        "ac": size(centered(x)),
        "energy": size(x),
        "slope": amp(x, first),
        "scale": amp(x, prior),
        "outer": dc((x - first).reshape(-1, 12, 16, 128)[:, :3].reshape(-1, 48, 128)),
    }


@contextmanager
def observe(split, hook, *, evaluations=4, packet=None):
    from realtime.gpu import avatarforever as worker

    if evaluations not in (2, 4):
        raise ValueError("Unsupported schedule")
    if packet is not None and (not split or packet not in (0, 1)):
        raise ValueError("Choose a valid split packet")
    original = worker.EulerDiffusionStep.step
    ticks = 0

    def replace(self, latent, prediction, sigmas, step):
        nonlocal ticks
        part = (packet or 0) + ticks // evaluations
        if step != ticks % evaluations or part >= 1 + int(split):
            raise ValueError("Unexpected solver sequence")
        if (
            prediction.ndim != 3
            or prediction.shape[0] != 1
            or prediction.shape[1] % 192
            or prediction.shape[1] < 768
            or prediction.shape[2] < 128
        ):
            raise ValueError("Unexpected token layout")
        # The remaining two speculative codes are never read by a split prefix.
        offset = prediction.shape[1] - 768 + part * 384
        n = 384 if split else 768
        x = prediction[:, offset : offset + n, :128].reshape(-1, 192, 128)
        new = hook(step + (4 - evaluations), part, x)
        if new is not None:
            if new.shape != x.shape:
                raise ValueError("Incompatible readout")
            prediction = prediction.clone()
            prediction[:, offset : offset + n, :128].copy_(new.reshape(1, n, 128))
        ticks += 1
        return original(self, latent, prediction, sigmas, step)

    with patch.object(worker.EulerDiffusionStep, "step", replace):
        yield
    if ticks != evaluations * (1 + int(split and packet is None)):
        raise ValueError("Missed solver evaluations")


def reference(src):
    cfg = json.loads((src / "protocol.json").read_text())
    if cfg["style"] or cfg["steps"] != 4 or not cfg.get("boundaries"):
        raise ValueError("Need retained four-step raw boundaries")
    if not (src / "complete.json").exists():
        raise ValueError("Reference incomplete")
    log = [json.loads(x) for x in (src / "blocks.jsonl").read_text().splitlines()]
    if len(log) != cfg["blocks"]:
        raise ValueError("Reference not contiguous")
    x = audio(len(log))
    if f.hasharr(x) != cfg["pcm"]:
        raise ValueError("Mismatched source track")
    return cfg, x, log


def tools(b, cfg, x):
    h, _, _ = pose(b, "call02", cfg["seed"])
    split = cfg["mode"] == "fast"
    drop = ("swap_cues", "cue_cache", "normalized_text") if cfg.get("lowmem") else ()
    g = engine(b, drop, 16 if split else 32, serial=split and not cfg.get("lowmem"))
    if split:
        install(g)
        g.defer_prefix = True
    measure(b, h, x, 0, cfg["mode"], g)
    first, _, _ = pose(b, cfg["portrait"], cfg["seed"])
    return g, first


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument(
        "--slices",
        nargs="+",
        required=True,
        help="start:stop, zero-indexed, exclusive end",
    )
    p.add_argument("--every", type=int, default=0)
    p.add_argument("--cool", type=float, default=0.31)
    a = p.parse_args()
    src = f.ROOT.parent / a.source
    cfg, x, log = reference(src)
    targets = set(range(0, len(log), a.every)) if a.every else set()
    for term in a.slices:
        lo, hi = map(int, term.split(":"))
        if not 0 <= lo < hi <= len(log):
            raise ValueError("Invalid probe region")
        targets.update(range(lo, hi))
    b = f.start()
    data_rows = []
    with torch.inference_mode(), solver(b, 4):
        g, base = tools(b, cfg, x)
        anchor = order(base[5][0])
        before = thermal.sample()
        for k, i in enumerate(sorted(targets)):
            h = restore(src, i, base[4], log[i])
            earlier = order(h[5][0])
            shots = [[], [], [], []]

            def tap(step, part, z, shots=shots):
                shots[step].append(z.clone())

            with observe(cfg["mode"] == "fast", tap):
                new, y, _ = measure(b, h, x, i * 32, cfg["mode"], g)
            if f.hasharr(y) != log[i]["sha"]:
                raise ValueError(("Replay drift", i))
            light = np.array(log[i]["light"]).reshape(4, 8)
            for step, parts in enumerate([*shots, [order(new[5][0])]]):
                vals = data(earlier, torch.cat(parts), anchor)
                tab = torch.stack(list(vals.values()), dim=1).float().cpu().numpy()
                if not np.isfinite(tab).all():
                    raise RuntimeError("Invalid measurements")
                for frame in range(4):
                    data_rows.append(
                        {
                            "i": i,
                            "step": step,
                            "code": frame,
                            "mean": float(light[frame].mean()),
                            "low": float(light[frame].min()),
                            **dict(zip(vals, tab[frame].tolist(), strict=True)),
                        }
                    )
            if k % 16 == 0:
                thermal.verify(before, thermal.sample())
                print(k, len(targets), i)
            if a.cool:
                time.sleep(a.cool)
        thermal.verify(before, thermal.sample())
    write(f.ROOT / "signals.csv", data_rows)
    f.write("complete.json", dict(**vars(a), samples=len(targets), rows=len(data_rows)))


if __name__ == "__main__":
    main()
