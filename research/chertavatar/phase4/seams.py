"""Estimate the cost of a return to an earlier, entirely silent block.

Each proposal uses only the already displayed prefix. The right endpoint
is exclusive. Larger, dense measurements are reserved for validation.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Transition:
    face: float
    body: float
    light: float
    velocity: float


def gray(x):
    if x.ndim != 4 or x.shape[1:] != (384, 512, 3) or x.dtype != np.uint8:
        raise ValueError("Expected full uncropped 512-wide RGB")
    return (
        x[..., 0] * np.float32(0.299)
        + x[..., 1] * np.float32(0.587)
        + x[..., 2] * np.float32(0.114)
    )


def measurements(frames, region):
    """Compare real consecutive steps and all cross-boundary transitions."""
    x, y, w = region
    y += round(0.23 * w)
    if frames.ndim != 3 or frames.shape[1:] != (384, 512) or frames.dtype != np.float32:
        raise ValueError("Wrong luminance shape")
    if not (w >= 35 and w <= x <= 512 - w and w <= y <= 384 - w):
        raise ValueError("Reference region outside the visible area")
    face = frames[:, y - w : y + w : 2, x - w : x + w : 2].copy()
    body = frames[:, max(270, y + w) : 370 : 2, 50:462:2].copy()
    if body.shape[1] < 8:
        raise ValueError("No torso region available")
    light = frames.mean((1, 2))

    def compare(left, right):
        if not (0 < left < len(frames) and 0 <= right < len(frames) - 1):
            raise ValueError("Motion evidence missing next to candidate seam")
        d = face[right] - face[left]
        return Transition(
            float(np.abs(d).mean()),
            float(np.abs(body[right] - body[left]).mean()),
            float(abs(light[right] - light[left])),
            float(
                np.abs(
                    d
                    - 0.5
                    * ((face[left] - face[left - 1]) + (face[right + 1] - face[right]))
                ).mean()
            ),
        )

    return compare


def path(frames, region, stride, *, lo=4, hi=10):
    """Rank on the *same* prefix. Use natural 95th percentiles for scale."""
    if stride < 3 or not lo <= hi or lo < 3 or len(frames) % stride:
        raise ValueError("Expected complete quiet blocks")
    blocks = len(frames) // stride
    compare = measurements(frames, region)
    natural = [
        list(vars(compare(i - 1, i)).values()) for i in range(2, len(frames) - 1)
    ]
    scale = np.maximum(np.quantile(natural, 0.95, axis=0), [0.25, 0.15, 0.04, 0.25])
    for end in range(lo, blocks + 1):
        for start in range(max(0, end - hi), end - lo + 1):
            diff = compare(end * stride - 1, start * stride)
            ratios = np.array(list(vars(diff).values())) / scale
            yield dict(
                start=start,
                stop=end,
                blocks=end - start,
                **vars(diff),
                worst=float(ratios.max()),
                average=float(ratios.mean()),
                score=float(0.7 * ratios.max() + 0.3 * ratios.mean()),
            )


def short_screen():
    """Existing 6.25 Hz diagnostic data. Use only to reject obvious cuts."""
    import hashlib
    import json

    from inputs import ROOT

    def load(folder, name):
        return [json.loads(r) for r in (folder / name).read_text().splitlines()]

    regions = json.loads((ROOT.parent / "regions" / "regions.json").read_text())
    count = 0
    for job in ["watch", "watch2"]:
        folder = ROOT.parent / job
        points = load(ROOT.parent / (job + "-sc"), "tracks.jsonl")
        for label in ("balance", "attendMiddle"):
            clips = {
                r["i"]: r for r in load(folder, "blocks.jsonl") if r["method"] == label
            }
            who = clips[0]["portrait"]
            raw = []
            for i in range(7, 43):
                if not clips[i]["silence"]:
                    raise ValueError("Non-quiet recording")
                image = np.load(folder / f"{who}-{label}-{i}.npy", allow_pickle=False)
                if (
                    image.shape != (8, 384, 512, 3)
                    or hashlib.sha256(image.tobytes()).hexdigest() != clips[i]["sha"]
                ):
                    raise ValueError("Mismatched clip")
                raw.append(gray(image))
            for n in (12, 36):
                samples = np.concatenate(raw[:n])
                for row in path(samples, regions[who]["region"], 8):
                    p = [
                        v
                        for v in points
                        if v["method"] == label
                        and row["start"] + 7 <= v["i"] < row["stop"] + 7
                    ]
                    if len(p) != 8 * row["blocks"] or any(
                        r["gap"] is None or not r["silent"] for r in p
                    ):
                        raise ValueError("Missing quiet samples")
                    row.update(
                        key=who,
                        method=label,
                        prefix=n,
                        opened=sum(r["gap"] > 0.08 for r in p),
                        head=float(np.median([r["head"] for r in p])),
                        shoulder=float(np.median([r["shoulder"] for r in p])),
                    )
                    with (ROOT / "cuts.jsonl").open("a") as h:
                        h.write(json.dumps(row, allow_nan=False) + "\n")
                    count += 1
    (ROOT / "complete.json").write_text(json.dumps({"rows": count}) + "\n")


if __name__ == "__main__":
    short_screen()
