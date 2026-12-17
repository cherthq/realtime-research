"""Compare two native token grids at the same display size and clock.

The random seed is shared. Noise tensor dimensionality and actual motion
change with the spatial grid. No pixel match is assumed across grids.
"""

import argparse
import json

import cv2
import numpy as np
import score
from inputs import ASSETS, ROOT, cases

from .score_review import write
from .score_seams import changes


def read(job, method="match"):
    folder = ROOT.parent / job
    rows = score.rows(folder / "clips.jsonl")
    if len(rows) != json.loads((folder / "complete.json").read_text())["clips"]:
        raise ValueError("Partial renders")
    pairs = {}
    for r in rows:
        if r["method"] == method and not r["stress"]:
            key = r["key"], r["shift"]
            if key in pairs:
                raise ValueError("Duplicate condition")
            pairs[key] = r
    if len(pairs) != 8:
        raise ValueError("Expected paired display grid")
    return pairs


def frame(job, row, hw):
    source = np.load(
        ROOT.parent / job / (row["digest"] + ".npy"), mmap_mode="r", allow_pickle=False
    )
    if source.shape[1:] != (*hw, 3) or score.sha(source) != row["digest"]:
        raise ValueError("Corrupt display input")
    return source


def textures(y):
    # Spatial energy is a texture indicator only. It can also reward noise.
    region = y[:, 80:350, 160:480]
    edge = np.array([np.abs(cv2.Laplacian(x, cv2.CV_32F)).mean() for x in region])
    return float(np.median(edge))


def main(small, large):
    source = {r["key"]: r["source"] for r in cases()}
    a, b = read(small), read(large)
    if a.keys() != b.keys():
        raise ValueError("Unpaired resolutions")
    for key in sorted(a):
        left, right = a[key], b[key]
        if any(left[k] != right[k] for k in ["offset", "pause", "seed", "first_ticks"]):
            raise ValueError("Unmatched start")
        native = frame(small, left, (384, 512))
        wide = frame(large, right, (480, 640))
        up = np.stack(
            [cv2.resize(x, (640, 480), interpolation=cv2.INTER_CUBIC) for x in native]
        )
        down = np.stack(
            [cv2.resize(x, (512, 384), interpolation=cv2.INTER_AREA) for x in wide]
        )
        rgb = np.concatenate((up, wide), axis=2)
        meta, curves = [], []
        methods = ["up512", "native640"]
        for label, standard, display in zip(
            methods, (native, down), (up, wide), strict=True
        ):
            y = np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in display])
            curves.append(
                np.abs(np.diff(y.astype(np.int16), axis=0))
                .mean((1, 2))
                .round(4)
                .tolist()
            )
            stats = changes(standard, left["offset"])
            joins = [r["jump"] for r in stats["boundaries"] if r["type"] == "block"]
            meta.append(
                {
                    "key": key[0],
                    "shift": key[1],
                    "method": label,
                    "texture": textures(y),
                    "common_detail": stats["detail"],
                    "luma_p95": stats["luma_step_p95"],
                    "step": float(np.median(joins)),
                    "velocity": stats["velocity"],
                }
            )
        name = f"{key[0]}-{key[1]}"
        pcm = ASSETS / "continuous" / source[key[0]] / "recorded.pcm"
        ticks = write(ROOT / (name + ".mp4"), rgb, left, pcm)
        score.append(
            "segments.jsonl",
            {
                "name": name,
                "change": curves,
                "methods": methods,
                "frames": ticks,
                "ticks": len(rgb),
                "offset": left["offset"],
                "pause": left["pause"],
                "stress": False,
                "display": meta,
            },
        )
        print(name, ticks, flush=True)
    (ROOT / "complete.json").write_text(json.dumps({"pairs": len(a)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("small")
    parser.add_argument("large")
    args = parser.parse_args()
    main(args.small, args.large)
