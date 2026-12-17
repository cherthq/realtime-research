"""Distinguish a spatial color mismatch from a change in the palette.

No histogram matching is applied to a picture. Only the weight of a
possible correction to the previous motion state is under consideration.
"""

import json
import os
from pathlib import Path

import numpy as np

from phase3.axis_design import CONFIRM

PORTRAITS = (
    "call02",
    "call03",
    "call04",
    "call06",
    "call07",
    "call08",
    "call09",
    "call10",
)
MOTIONS = ("still", "roll", "pan", "local")
CASTS = ("none", "luma", "green", "blue", "side", "split")
SHIFTS = (-6, -3, 3, 6)
GAINS = (-3, -1.5, 1.5, 3)


def residual(x):
    if x.ndim != 4 or x.shape[1] != 3:
        raise ValueError("Expected channel first RGB planes")
    return (
        x
        - (x * x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(
            1, keepdim=True
        )
    ).flatten(2)


class Palette:
    def __init__(self, anchor):
        if len(anchor) != 1:
            raise ValueError("Use one starting frame")
        self.start = residual(anchor.float())
        self.sorted = self.start.sort(dim=-1).values

    def assess(self, x):
        sample = residual(x.float())
        if sample.shape[1:] != self.start.shape[1:]:
            raise ValueError("Different color grids")
        direct = (sample - self.start).abs().mean((1, 2))
        lower = (sample.sort(dim=-1).values - self.sorted).abs().mean((1, 2))
        # A motionless, unchanged frame needs no color intervention.
        ratio = (lower / direct.clamp_min(1e-4)).clamp(0, 1)
        t = (3 * ratio - 1).clamp(0, 1)
        return direct, lower, ratio, t.square() * (3 - 2 * t)


def displace(anchor, region):
    """Integer sampling avoids changes from interpolation or quantization."""
    import torch

    y, x = torch.meshgrid(torch.arange(48), torch.arange(64), indexing="ij")
    dx, dy, width = region
    radius = ((8 * x + 4 - dx) ** 2 + (8 * y + 4 - dy - width * 0.3) ** 2) / width**2
    local = torch.exp(-0.5 * radius)
    for kind in MOTIONS:
        for offset in (0,) if kind == "still" else SHIFTS:
            if kind == "roll":
                sample = anchor.roll(offset, 3)
            else:
                delta = local if kind == "local" else 1
                src = (x - offset * delta).round().long().clamp(0, 63)
                sample = anchor[:, :, y, src]
            yield kind, offset, sample


def lighting(anchor, *, vertical=False):
    import torch
    import torch.nn.functional as F

    from phase3.color_axis import target

    loads = [("none", 0, torch.zeros_like(anchor))]
    for cast in (*CASTS[1:], *(("vertical",) if vertical else ())):
        pattern = F.interpolate(
            target("split" if cast == "vertical" else cast, anchor.device),
            size=(48, 64),
            mode="bilinear",
            align_corners=False,
        )
        if cast == "vertical":
            pattern = F.interpolate(
                pattern.transpose(2, 3),
                size=(48, 64),
                mode="bilinear",
                align_corners=False,
            )
        loads.extend((cast, v, pattern * v) for v in GAINS)
    return loads


def challenge(guard, region):
    import torch

    anchor = guard.anchor
    measure = Palette(anchor)
    loads = lighting(anchor)
    fields = torch.cat([x for _, _, x in loads])
    for motion, offset, shifted in displace(anchor, region):
        current = (shifted + fields).clamp(0, 255)
        raw = guard.chroma(current).float()
        direct, lower, ratio, soft = measure.assess(current)
        desired = residual(shifted) - residual(current)
        # Report alignment before gating. The candidates only scale this
        # observed vector. A negative dot product is a harmful direction.
        dot = (desired * raw.flatten(2)).mean((1, 2))
        norm = raw.square().mean((1, 2, 3))
        power = desired.square().mean((1, 2))
        for i, (cast, strength, _) in enumerate(loads):
            yield {
                "motion": motion,
                "offset": offset,
                "cast": cast,
                "level": strength,
                "direct": float(direct[i]),
                "lower": float(lower[i]),
                "ratio": float(ratio[i]),
                "soft": float(soft[i]),
                "energy": float(norm[i]),
                "dot": float(dot[i]),
                "target": float(power[i]),
            }


def saved(folder, key):
    import torch

    from phase3.photometry import ColorMap, TintGuard

    def load(name):
        return torch.from_numpy(
            np.load(folder / (key + name + ".npy"), allow_pickle=False)
        )

    guard = TintGuard(load(""))
    compare = Palette(guard.anchor)
    # 8 ticks sampled with stride 4, of which the last four samples
    # correspond to the second half used by the prior.
    for i in range(240):
        x = load("-balance-" + str(i))
        if x.shape != (8, 384, 512, 3) or x.dtype != torch.uint8:
            raise ValueError("Unknown motion samples")
        low = ColorMap.planes(x[4:])
        direct, lower, ratio, soft = compare.assess(low)
        raw = guard.chroma(low)
        scale = soft[:, None, None, None]
        yield {
            "block": i,
            "direct": float(direct.mean()),
            "lower": float(lower.mean()),
            "ratio": float(ratio.mean()),
            "soft": float(soft.mean()),
            "energy": float(raw.square().mean()),
            "retained": float((raw * scale).square().mean()),
        }


def main():
    import torch

    from phase3.photometry import TintGuard

    root = Path(os.environ["CHERT_OUTPUT"])
    dest = root / os.environ["CHERT_JOB"]
    regions = json.loads((root / "regions/regions.json").read_text())

    def record(name, records):
        with (dest / name).open("x") as f:
            n = 0
            for row in records:
                print(json.dumps(row, allow_nan=False), file=f)
                n += 1
            return n

    def tests():
        for key in PORTRAITS:
            start = np.load(root / "face" / (key + ".npy"), allow_pickle=False)
            layer = TintGuard(torch.from_numpy(start))
            for item in challenge(layer, regions[key]["region"]):
                yield dict(key=key, **item)

    def samples():
        for job, (key, _) in CONFIRM.items():
            for item in saved(root / job, key):
                yield dict(job=job, key=key, **item)

    n = record("challenge.jsonl", tests())
    m = record("saved.jsonl", samples())
    (dest / "complete.json").write_text(json.dumps({"pairs": n, "checks": m}))


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
