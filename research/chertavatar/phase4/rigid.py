"""Estimate a local translation path with the eight generated ticks of a repair.

Only for the first silent windows at a confirmed interruption. Decoder and
diffusion state never consume this proposed output. The foreground support
comes from the known reference. Measurements use adjacent generated frames.
"""

from itertools import pairwise

import numpy as np

CAP = 2.5
RANGE = 8


def position_solver(curvature=1, velocity=4):
    """Map 9 measurements to offsets at indices 2..6, endpoints unchanged."""
    if min(curvature, velocity) < 0 or not np.isfinite([curvature, velocity]).all():
        raise ValueError("Expected finite nonnegative costs")
    d = np.diff(np.eye(9), axis=0)
    losses = np.vstack(
        [np.sqrt(curvature) * np.diff(d, axis=0), np.sqrt(velocity) * d[1:-1]]
    )
    dof = losses[:, 2:7]
    return np.linalg.solve(np.eye(5) + dof.T @ dof, -dof.T @ losses)


def offsets(steps, kernel, cap=CAP, *, floor=1):
    if (
        steps.shape != (8, 2)
        or not np.isfinite(steps).all()
        or kernel.shape != (5, 9)
        or not 0 < cap <= CAP
    ):
        raise ValueError("Unknown path support or limit")
    # Do not chase tracker noise during a stationary interval.
    if floor not in (1, 2):
        raise ValueError("Unknown activation threshold")
    weight = np.clip(np.linalg.norm(steps, axis=1).max() - floor, 0, 1)
    delta = kernel @ np.vstack([np.zeros(2), steps.cumsum(axis=0)])
    norm = np.linalg.norm(delta, axis=1, keepdims=True)
    return (delta * weight / np.maximum(1, norm / cap)).astype(np.float32)


def locate(a, b):
    import cv2

    r = RANGE
    match = cv2.matchTemplate(b, a[r:-r, r:-r], cv2.TM_CCOEFF_NORMED)
    _, quality, _, (x, y) = cv2.minMaxLoc(match)
    if quality < 0.8 or min(x, y) < 1 or max(x, y) >= 2 * r:
        return None

    def refine(left, right):
        d = left + right - 2 * quality
        return (left - right) * 0.5 / d if d < -1.0e-6 else 0

    return (
        x - r + refine(match[y, x - 1], match[y, x + 1]),
        y - r + refine(match[y - 1, x], match[y + 1, x]),
    )


class FacePath:
    """All CPU grids are prepared per reference. A call retains no video."""

    def __init__(self, region, *, velocity=4, floor=1):
        self.floor = floor
        x, y, w = region
        if not (32 <= w <= 160 and 0 < x < 512 and 0 < y < 384):
            raise ValueError("Uncalibrated portrait")
        self.kernel = position_solver(velocity=velocity)

        def box(dx, top, bottom):
            return (
                slice(max(0, round(y - top * w)), min(384, round(y + bottom * w))),
                slice(max(0, round(x - dx * w)), min(512, round(x + dx * w))),
            )

        self.eyes = box(0.57, 0.40, 0.39)
        self.target = box(1.65, 1.58, 2.08)
        yy, xx = np.mgrid[self.target].astype(np.float32)
        radius = np.hypot((xx - x) / w, (yy - y - 0.25 * w) / (1.10 * w))
        alpha = np.clip((1.58 - radius) / 0.64, 0, 1)
        self.gain = (alpha * alpha * (3 - 2 * alpha))[..., None]
        self.origin = np.stack([xx, yy], axis=-1)
        self.planar = (xx, yy)

    def estimate(self, prior, frames):
        import cv2

        images = [
            cv2.cvtColor(im[self.eyes], cv2.COLOR_RGB2GRAY)
            for group in (prior, frames[:7])
            for im in group
        ]
        motion = [locate(a, b) for a, b in pairwise(images)]
        if any(v is None for v in motion):
            return np.zeros((5, 2), np.float32), False
        return offsets(np.asarray(motion), self.kernel, floor=self.floor), True

    def apply(self, prior, frames, *, pool=None):
        """Return a new readout. Never change the committed prefix or cache."""
        import cv2

        if (
            prior.shape != (2, 384, 512, 3)
            or frames.shape not in ((8, 384, 512, 3), (16, 384, 512, 3))
            or prior.dtype != np.uint8
            or frames.dtype != np.uint8
        ):
            raise ValueError(
                "Expected two committed pictures and a repair or continuation"
            )
        delta, ok = self.estimate(prior, frames)
        output = frames.copy()

        def render(i):
            d = delta[i]
            if pool is None:
                xx, yy = self.origin - d * self.gain, None
            else:
                # Same float32 arithmetic as the interleaved map. Each
                # task owns one complete target and both of its scratch planes.
                gain = self.gain[..., 0]
                xx = self.planar[0] - d[0] * gain
                yy = self.planar[1] - d[1] * gain
            cv2.remap(
                frames[i],
                xx,
                yy,
                cv2.INTER_CUBIC,
                dst=output[i][self.target],
                borderMode=cv2.BORDER_REFLECT_101,
            )

        jobs = np.flatnonzero(np.abs(delta).max(axis=1) >= 1 / 32)
        if pool is None:
            for i in jobs:
                render(i)
        else:
            # Complete every writer before publishing the repaired picture.
            list(pool.map(render, jobs))
        return output, float(np.linalg.norm(delta, axis=1).max()), ok


def configure_reference(label):
    """Build and validate both one-call readouts outside the render measurement."""
    import json
    from pathlib import Path

    from inputs import ROOT, digest

    doc = json.loads((ROOT.parent / "regions" / "regions.json").read_text())[label]
    portrait = (
        Path(__file__).resolve().parents[3]
        / "realtime"
        / "demo-avatars"
        / (label + ".png")
    )
    if digest(portrait) != doc["sha"]:
        raise ValueError("Unmatched head region")
    return {floor: FacePath(doc["region"], floor=floor) for floor in (1, 2)}
