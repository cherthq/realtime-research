"""Contact sheets for failure analysis. Keep portraits private."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .face_report import spans
from .landmarks import OLD


def resolve(label, root):
    if label in OLD:
        name, method = OLD[label]
        return Path(os.environ["CHERT_PREV"]) / name, method
    _, name, m = label.split(":")
    return root.parent / name, m


class Reader:
    def __init__(self, src, who, arm):
        p = src / (who + "-" + arm.split(":")[0] + "-0.csv")
        self.raw = np.genfromtxt(p, names=True, delimiter=",")
        self.who = who
        self.root, self.method = resolve(arm, src)
        self.index = {
            r["i"]: r
            for r in (
                json.loads(z)
                for z in (self.root / "blocks.jsonl").read_text().splitlines()
            )
            if r["portrait"] == who and r["method"] == self.method
        }
        self.cache = {}
        self.lid = 0.5 * (
            self.raw["left"][1:] / self.raw["left"][0]
            + self.raw["right"][1:] / self.raw["right"][0]
        )

    def frame(self, t):
        i, j = divmod(t, 32)
        if i not in self.cache:
            y = np.load(
                self.root / f"{self.who}-{self.method}-{i}.npy", allow_pickle=False
            )
            if hashlib.sha256(y.tobytes()).hexdigest() != self.index[i]["sha"]:
                raise ValueError("Frame mismatch")
            self.cache[i] = y
        return self.cache[i][j]

    def center(self, mark):
        if mark == "low":
            left, right = max(
                spans(self.lid < 0.70)
                or [(int(np.nanargmin(self.lid)), int(np.nanargmin(self.lid)) + 1)],
                key=lambda x: x[1] - x[0],
            )
            return (left + right - 1) // 2
        if mark == "pause":
            return int(9 * 32 + 16)
        if mark == "gap":
            return int(
                np.nanargmax(self.raw["gape"][1 + 8 * 32 : 1 + 12 * 32]) + 8 * 32
            )
        if mark == "jerk":
            return int(np.nanargmax(abs(np.diff(self.raw["gape"][1:], n=2))) + 1)
        if mark == "blink":
            return int(np.nanargmin(self.lid))
        return int(mark)


def main():
    from inputs import ROOT
    from PIL import Image, ImageDraw

    ap = argparse.ArgumentParser()
    ap.add_argument("--people", nargs="+", default=["call02", "call07"])
    ap.add_argument("--arms", nargs="+", default=["whole4", "split2"])
    ap.add_argument("--tracks", nargs="+", default=["faces01"])
    ap.add_argument("--mark", default="low")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--match", action="store_true")
    args = ap.parse_args()
    n = 7
    w = 164
    h = 184
    cover = Image.new(
        "RGB", (w * n, h * len(args.people) * len(args.arms)), (31, 32, 37)
    )
    draw = ImageDraw.Draw(cover)
    k = 0
    for who in args.people:
        origin = None
        for arm in args.arms:
            name = arm.split(":")[0]
            (src,) = [
                ROOT.parent / j
                for j in args.tracks
                if (ROOT.parent / j / f"{who}-{name}-0.csv").exists()
            ]
            r = Reader(src, who, arm)
            mid = r.center(args.mark)
            if origin is None:
                origin = mid
            if args.match:
                mid = origin
            for i in range(n):
                t = max(0, min(len(r.lid) - 1, mid + (i - 3) * args.stride))
                data = r.raw[t + 1]
                x, y, s = map(round, [data["cx"], data["cy"], 1.05 * data["size"]])
                tile = Image.fromarray(r.frame(t)).crop((x - s, y - s, x + s, y + s))
                cover.paste(
                    tile.resize((w - 1, w - 1), Image.Resampling.BICUBIC),
                    (i * w, k * h + 20),
                )
                title = f"{who} {name} " if i == 0 else ""
                draw.text(
                    (i * w + 4, k * h + 3),
                    title + f"t{t}  {r.lid[t]:.2f}",
                    (238, 238, 241),
                )
            k += 1
    cover.save(ROOT / "sample.png")
    (ROOT / "complete.json").write_text(json.dumps(dict(**vars(args), cells=n * k)))


if __name__ == "__main__":
    main()
