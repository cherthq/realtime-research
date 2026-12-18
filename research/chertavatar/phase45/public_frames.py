"""Make private matched contact sheets, including failures instead of highlights."""

import argparse
import hashlib
import json

import numpy as np

from .external import ticks
from .external_read import read
from .intervals import read as read_csv


def markers(series):
    t, *rest = [list(x) for x in series.values()]
    if any(t != val for val in rest) or not t:
        raise ValueError("Unmatched display samples")
    picks = {t[0]: ["first"], t[len(t) // 2]: ["middle"], t[-1]: ["last"]}
    for method, curve in series.items():
        picks.setdefault(min(curve, key=curve.get), []).append("min " + method)
    return picks


def extract(src, item, blocks, which):
    keep, _, _ = ticks(item)
    for t in which:
        i = t // 32
        path = src / f"{item['key']}-{i}.npy"
        frames = np.load(path, allow_pickle=False)
        loc = keep[keep // 32 == i]
        index = np.flatnonzero(loc == t).item()
        if hashlib.sha256(frames).hexdigest() != blocks[i]["saved"]:
            raise ValueError("Unverified sample")
        yield frames[index]


def sheet(rows, name, light):
    from PIL import Image, ImageDraw

    key = rows[0][1]["key"]
    if any(row[1] != rows[0][1] for row in rows):
        raise ValueError("Unrelated subjects")
    markers_at = markers(light)
    ts = sorted(markers_at)
    w, h = 320, 240
    board = Image.new(
        "RGB", ((w + 6) * len(ts), 70 + (h + 31) * len(rows)), (14, 16, 21)
    )
    pen = ImageDraw.Draw(board)
    pen.text(
        (4, 5),
        f"StreamEval dev {key}  /  renderer diagnostics at matched times",
        fill="#ffffff",
    )
    for j, t in enumerate(ts):
        pen.text(((w + 6) * j + 4, 31), f"{t * 0.04:.2f} s", fill="#ffffff")
        pen.text(((w + 6) * j + 4, 48), "  ".join(markers_at[t]), fill="#c8cbd7")
    for i, ((src, item, blocks), method) in enumerate(zip(rows, light, strict=True)):
        z = 70 + i * (h + 31)
        for j, (t, rgb) in enumerate(
            zip(ts, extract(src, item, blocks, ts), strict=True)
        ):
            x = (w + 6) * j + 3
            board.paste(
                Image.fromarray(rgb).resize((w, h), Image.Resampling.LANCZOS), (x, z)
            )
            pen.text(
                (x + 3, z + h + 4),
                f"{method}   /   mean {light[method][t]:.1f}",
                fill="#d8dfed",
            )
    board.save(name, quality=93)


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+")
    args = p.parse_args()
    streams = {}
    samples = {}
    for job in args.jobs:
        src = ROOT.parent / job
        method = json.loads((src / "protocol.json").read_text())["method"]
        if method in streams:
            raise ValueError("Repeated method")
        streams[method] = [(src, item, blocks) for _, item, blocks in read(src)]
        for record in read_csv(ROOT.parent / ("body" + job) / "light.csv"):
            col = samples.setdefault(record["key"], {}).setdefault(method, {})
            col[int(record["t"])] = float(record["light"])
    for pack in zip(*streams.values(), strict=True):
        key = pack[0][1]["key"]
        sheet(pack, ROOT / (key + ".jpg"), samples[key])
    (ROOT / "complete.json").write_text(
        json.dumps(dict(jobs=args.jobs, keys=list(samples)))
    )


if __name__ == "__main__":
    main()
