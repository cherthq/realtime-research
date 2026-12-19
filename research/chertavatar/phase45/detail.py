"""Compare the two live rasters at equal display size, off the timing path."""

import argparse
import csv
import hashlib
import json

import numpy as np

from .design import TRANSFER
from .quality import ticks

ITEMS = {"small": "mixsplit", "trim": "detail512", "large": "detail640"}
NORM = {**ITEMS, "large": "detaildown"}


def scale(y, size):
    from PIL import Image

    if (
        size not in (512, 640)
        or y.ndim != 4
        or y.dtype != np.uint8
        or y.shape[2] not in (512, 640)
        or tuple(y.shape[1::2]) != (y.shape[2] * 3 // 4, 3)
    ):
        raise ValueError("Need RGB on the 4:3 test grid")
    if y.shape[2] == size:
        return y
    return np.stack(
        [
            np.asarray(
                Image.fromarray(pic).resize(
                    (size, size * 3 // 4), Image.Resampling.LANCZOS
                )
            )
            for pic in y
        ]
    )


def material(src, key, width=None):
    if not (src / "complete.json").is_file():
        raise ValueError("Missing input")
    if width is None:
        width = 640 if src.name == "detail640" else 512
    if width not in (512, 640):
        raise ValueError("Unexpected source width")
    rows = [json.loads(x) for x in (src / "blocks.jsonl").read_text().splitlines()]
    entries = [r for r in rows if r["method"] == "fast" and r["portrait"] == key]
    if [e["i"] for e in entries] != list(range(24)):
        raise ValueError("Incomplete trajectory")
    for r in entries:
        x = np.load(src / f"{key}-fast-{r['i']}.npy", allow_pickle=False)
        if (
            x.dtype != np.uint8
            or x.shape != (32, width * 3 // 4, width, 3)
            or hashlib.sha256(x.tobytes()).hexdigest() != r["sha"]
        ):
            raise ValueError("Wrong source frames")
        yield r, x


def rescale(dst):
    from PIL import Image

    path = dst.parent / ITEMS["large"]
    cfg = json.loads((path / "protocol.json").read_text())
    if (
        cfg["width"] != 640
        or cfg["height"] != 480
        or not cfg["trim"]
        or not cfg["mixed"]
    ):
        raise ValueError("Wrong analysis source")
    srcs = {name: dst.parent / job for name, job in ITEMS.items()}
    (dst / "protocol.json").write_text(
        json.dumps(
            {
                "source": path.name,
                "operation": "Lanczos display at 512 x 384",
                "mixed": cfg["mixed"],
                "blocks": cfg["blocks"],
                "pcm": cfg["pcm"],
                "width": 512,
                "height": 384,
            }
        )
    )
    n = 0
    with (dst / "blocks.jsonl").open("x") as log:
        for key in TRANSFER:
            # Save three full-resolution, equally displayed, published ticks.
            # The fixed times include three different speech windows.
            samples = []
            for triples in zip(*(material(p, key) for p in srcs.values()), strict=True):
                r, rgb = triples[-1]
                i = r["i"]
                small = scale(rgb, 512)
                digest = hashlib.sha256(small.tobytes()).hexdigest()
                log.write(
                    json.dumps(
                        dict(
                            i=i,
                            method="fast",
                            portrait=key,
                            sha=digest,
                            from_rgb=r["sha"],
                        )
                    )
                    + "\n"
                )
                np.save(dst / f"{key}-fast-{i}.npy", small, allow_pickle=False)
                if i in (2, 11, 21):
                    j = ticks(i, False)[0]
                    samples.append(
                        np.concatenate(
                            [scale(seq[j : j + 1], 640)[0] for _, seq in triples],
                            axis=1,
                        )
                    )
                n += 1
            img = Image.fromarray(np.concatenate(samples))
            img.save(dst / f"{key}.png", compress_level=2)
    (dst / "complete.json").write_text(json.dumps({"blocks": n, "order": list(ITEMS)}))


def score(dst):
    from .quality import native

    net = native()
    count = 0
    with (dst / "each.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "arm", "block", "tick", "grid", "musiq"])
        for key in TRANSFER:
            for arm, job in ITEMS.items():
                labels, frames = [], []
                for r, y in material(dst.parent / job, key):
                    i = r["i"]
                    t = ticks(i, False)
                    labels += [(i, j) for j in t]
                    frames.extend(y[t])
                for grid in (512, 640):
                    q = scale(np.stack(frames), grid)
                    scores = net(key, q)
                    for (i, j), s in zip(labels, scores, strict=True):
                        if not np.isfinite(s):
                            raise ValueError("Nonfinite score")
                        w.writerow((key, arm, i, j, grid, round(float(s), 6)))
                        count += 1
    (dst / "complete.json").write_text(json.dumps(dict(count=count)))


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("display", "musiq"))
    a = p.parse_args()
    (score if a.task == "musiq" else rescale)(ROOT)


if __name__ == "__main__":
    main()
