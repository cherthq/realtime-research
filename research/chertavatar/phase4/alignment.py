"""Separate motion from color differences on a coarse, private measurement.

A recovered displacement is used *only* to estimate a change in color.
The caller's pictures and the visual history keep their original geometry.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from phase3.axis_design import CONFIRM

from .palette import PORTRAITS, displace, lighting, residual
from .propagation_design import TRIALS

METHODS = ("fixed", "tiles", "shift", "both", "known")
DIAGONALS = (
    (-6, -4),
    (-3, 2),
    (4, -3),
    (6, 4),
    (-5.25, 2.5),
    (-2.5, -3.25),
    (2.5, 4.5),
    (5.25, -1.75),
)


def tile(x):
    return x.reshape(*x.shape[:2], 2, 24, 2, 32).transpose(3, 4).flatten(3)


class Register:
    def __init__(self, guard):
        import torch

        self.guard = guard
        self.a = guard.anchor
        if self.a.shape != (1, 3, 48, 64) or self.a.dtype != torch.float32:
            raise ValueError("Expected a 512-wide calibration")
        self.y, self.x = torch.meshgrid(
            *(torch.arange(n, device=self.a.device) for n in self.a.shape[2:]),
            indexing="ij",
        )
        self.anchor = self.luma(self.a)
        self.freq = torch.fft.rfft2(self.anchor).conj()
        self.values = self.tiles(self.a)
        self.sorted = self.values.sort(-1).values

    def tiles(self, x):
        return tile(residual(x).reshape_as(x))

    def luma(self, x):
        return (self.guard.luma_weights * x).sum(1)

    def confidence(self, x):
        t = self.tiles(x)
        # Four spatial tiles, three opponent channels. Aggregate cost
        # before taking the ratio to give flat patches little weight.
        d = (t - self.values).abs().mean((1, 2, 3))
        lower = (t.sort(-1).values - self.sorted).abs().mean((1, 2, 3))
        z = (3 * lower / d.clamp_min(1e-4) - 1).clamp(0, 1)
        return (z * z * (3 - 2 * z)).reshape(-1, 1, 1, 1)

    def translation(self, low):
        import torch

        if (
            low.ndim != 4
            or low.shape[1:] != self.a.shape[1:]
            or low.dtype != self.a.dtype
        ):
            raise ValueError("Use calibrated low RGB")
        power = torch.fft.rfft2(self.luma(low)) * self.freq
        corr = torch.fft.irfft2(power / power.abs().clamp_min(1e-5), s=(48, 64))
        loc = corr.flatten(1).argmax(1)
        dx = (loc % 64 + 32) % 64 - 32
        dy = (loc // 64 + 24) % 48 - 24
        # A large shift is outside the small-motion model.
        dx, dy = (x[:, None, None] for x in (dx, dy))
        xc = torch.minimum(torch.maximum(self.x, dx), 63 + dx)
        yc = torch.minimum(torch.maximum(self.y, dy), 47 + dy)

        def sample(z, x, y):
            grid = (y * 64 + x).flatten(1)[:, None, :].expand(-1, 3, -1)
            return z.expand_as(low).flatten(2).gather(2, grid).reshape_as(low)

        # Repeat the nearest measured displacement at any exposed border.
        obs = sample(low, xc, yc)
        diff = obs - sample(self.a, xc - dx, yc - dy)
        static = obs - sample(self.a, xc, yc)

        def error(image):
            plane = self.luma(image)
            return (
                (plane - plane.mean((1, 2), keepdim=True))
                .abs()
                .mean((1, 2), keepdim=True)
            )

        accept = (dx.abs() <= 12) & (dy.abs() <= 9) & (error(diff) < error(static))
        return (
            torch.where(accept[:, None], self.a + diff, low),
            dx.flatten() * accept.flatten(),
            dy.flatten() * accept.flatten(),
        )

    def detect(self, low, original=None):
        shifted, dx, dy = self.translation(low)
        fixed = self.guard.chroma(low)
        move = self.guard.chroma(shifted)
        result = {
            "fixed": fixed,
            "tiles": fixed * self.confidence(low),
            "shift": move,
            "both": move * self.confidence(shifted),
        }
        if original is not None:
            # Known geometry is a diagnostic, unavailable to the method.
            result["known"] = self.guard.chroma(self.a + (low - original))
        return result, dx, dy


def diagonals(a):
    import torch
    from torch.nn import functional as F

    y, x = torch.meshgrid(torch.arange(48), torch.arange(64), indexing="ij")
    for i, (dx, dy) in enumerate(DIAGONALS):
        grid = torch.stack([2 * (x - dx) / 63 - 1, 2 * (y - dy) / 47 - 1], dim=-1)[None]
        z = F.grid_sample(a, grid, align_corners=True, padding_mode="border")
        yield ("integer" if i < 4 else "fraction"), i, z


def probe(reg, loads, motion):
    import torch

    fields = torch.cat([v for _, _, v in loads])
    for mode, offset, shifted in motion:
        current = (shifted + fields).clamp(0, 255)
        preds, dx, dy = reg.detect(current, shifted)
        goal = residual(shifted) - residual(current)
        power = goal.square().mean((1, 2))
        for method, estimate in preds.items():
            dot = (goal * estimate.flatten(2)).mean((1, 2))
            energy = estimate.square().mean((1, 2, 3))
            for i, (cast, strength, _) in enumerate(loads):
                yield {
                    "mode": mode,
                    "offset": offset,
                    "challenge": cast,
                    "level": strength,
                    "method": method,
                    "dot": float(dot[i]),
                    "energy": float(energy[i]),
                    "target": float(power[i]),
                    "dx": int(dx[i]),
                    "dy": int(dy[i]),
                }


def main():
    import torch

    from phase3.photometry import TintGuard

    root = Path(os.environ["CHERT_OUTPUT"])
    p = root / os.environ["CHERT_JOB"]
    areas = json.loads((root / "regions/regions.json").read_text())
    n = 0
    with (p / "planes.jsonl").open("x") as f:
        for label, job, key in [
            *(("initial", "face", k) for k in PORTRAITS),
            *(("check", j, CONFIRM[j][0]) for j in TRIALS),
        ]:
            img = np.load(root / job / (key + ".npy"), allow_pickle=False)
            detector = Register(TintGuard(torch.from_numpy(img)))
            source = detector.a
            motion = (
                displace(source, areas[key]["region"])
                if job == "face"
                else diagonals(source)
            )
            for d in probe(detector, lighting(source, vertical=job != "face"), motion):
                f.write(
                    json.dumps({"job": label, "key": key, **d}, allow_nan=False) + "\n"
                )
                n += 1
    (p / "complete.json").write_text(json.dumps({"rows": n}))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
