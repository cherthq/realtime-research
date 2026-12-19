"""Count excursions before compression in the paired, unpublished packet study."""

import argparse
import hashlib
import json

import numpy as np

from .gamut import bounds
from .intervals import write

EARLY = {31: 43, 174: 186, 283: 312}
LATE = {760: 790, 911: 927, 1028: 1043}


def colors(y, limits):
    if y.shape != (32, 384, 512, 3) or y.dtype != np.uint8:
        raise ValueError("Need one complete video block")
    q = y[:, 2::4, 2::4].astype(np.int16)
    d = np.roll(q, 1, -1) - q
    outside = (np.concatenate([d, -d], -1) > limits + 64).any(-1)
    green = (q[..., 1] >= 192) & (q[..., 1] - q[..., 0] >= 96)
    cells = outside.reshape(32, 12, 8, 16, 8).any((2, 4))
    return np.stack([z.sum((1, 2)) for z in (green, outside, cells)], 1)


def read_rgb(src, row):
    y = np.load(src / f"{row['arm']}-{row['i']}.npy", allow_pickle=False)
    if hashlib.sha256(y.tobytes()).hexdigest() != row["sha"]:
        raise ValueError("Unpaired RGB")
    return y


def check_actions(r):
    arm = r["arm"]
    trace = r.get("decisions", [])
    if arm == "plain":
        if trace or r["actions"] or not r["exact"]:
            raise ValueError("Incorrect plain reference")
        return
    if (
        [x["start"] for x in trace] != [0, 16]
        or sum(x["accepted"] for x in trace) * 2 != r["actions"]
        or sum(x["tried"] for x in trace) != r["attempts"]
        or any(not 0 <= x["accepted"] <= x["tried"] <= 1 for x in trace)
    ):
        raise ValueError("Bad packet inspection log")
    if arm == "double" and (r["attempts"] != 2 or r["actions"] or not r["exact"]):
        raise ValueError("Repeated control changed")
    for x in trace:
        if x["accepted"] and not (
            x["hot"] > 0
            and 0 <= x["remaining"] <= 0.8 * x["hot"]
            and x["local"] > 0
            and 0 <= x["outside_mae"] < 1
        ):
            raise ValueError("Incorrect edit")


def score(src, block, limits, origin, previous):
    y = read_rgb(src, block)
    counts = colors(y, limits)
    check_actions(block)
    im = y[:, 2::6, 2::6].astype(np.int16)
    light = im.mean((1, 2, 3)).round(3)
    head = previous if previous is not None else im[:1]
    delta = np.abs(np.diff(np.concatenate([head, im]), axis=0)).mean((1, 2, 3))
    if not np.array_equal(light, block["light"]) or not np.array_equal(
        delta.round(4), block["move"]
    ):
        raise ValueError("RGB and event record disagree")
    steps = int(previous is None)
    jumps = np.abs(np.diff(np.r_[head.mean().round(3), light])) > 0.15 * origin
    row = dict(
        arm=block["arm"],
        boundary=block["start"],
        i=block["i"],
        exact=block["exact"],
        attempts=block.get("attempts", 0),
        accepted=block["actions"] // 2,
        front=block["front"],
        back=block["back"],
        green=int(counts[:, 0].sum()),
        excess=int(counts[:, 1].sum()),
        cells=int(counts[:, 2].sum()),
        peak=int(counts[:, 0].max()),
        dark=int((light < 0.5 * origin).sum()),
        bright=int((light > 1.5 * origin).sum()),
        jumps=int(jumps.sum()),
        freeze=int((delta[steps:] == 0).sum()),
        motion=float(delta.sum()),
    )
    return row, im[-1:].copy(), int(counts[:, 0].argmax())


def panel(src, lookup, arms, peaks, path):
    """Compare the SAME ticks at peak green for plain and each intervention."""
    from PIL import Image, ImageDraw

    ticks = sorted(set(peaks.values()))
    board = Image.new("RGB", (320 * len(arms), 268 * len(ticks)), (17, 21, 29))
    canvas = ImageDraw.Draw(board)
    for j, (i, k) in enumerate(ticks):
        for a, arm in enumerate(arms):
            rgb = read_rgb(src, lookup[arm, i])[k]
            tile = Image.fromarray(rgb).resize((320, 240), Image.Resampling.LANCZOS)
            board.paste(tile, (a * 320, j * 268 + 28))
            canvas.text(
                (a * 320 + 7, j * 268 + 6), f"{arm}     {i} + {k}/32", fill="white"
            )
    board.save(path, quality=95, subsampling=0)


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("job")
    a = p.parse_args()
    src = ROOT.parent / a.job
    cfg = json.loads((src / "protocol.json").read_text())
    if cfg["source"] != "gridtape04" or cfg["portrait"] != "call04" or not cfg["save"]:
        raise ValueError("Different trajectory")
    source = ROOT.parent / cfg["source"]
    limits = bounds(np.load(source / "start.npy", allow_pickle=False))
    original = list(map(json.loads, (source / "blocks.jsonl").read_text().splitlines()))
    log = list(map(json.loads, (src / "scores.jsonl").read_text().splitlines()))
    arms = [s for s in cfg["arms"] if s != "double"]
    lookup = {(r["arm"], r["i"]): r for r in log}
    result = []
    for first, end in cfg["ranges"]:
        peaks = {}
        for arm in cfg["arms"]:
            previous = None
            best = -1
            for i in range(first, end):
                r = lookup[arm, i]
                if (
                    r["start"] != first
                    or (r["sha"] == original[i]["sha"]) != r["exact"]
                ):
                    raise ValueError("Wrong starting point or exactness")
                row, previous, peak = score(src, r, limits, cfg["origin"], previous)
                result.append(row)
                if row["peak"] > best and arm != "double":
                    peaks[arm] = (i, peak)
                    best = row["peak"]
        panel(src, lookup, arms, peaks, ROOT / f"scan{first}.jpg")
    if (
        len(result) != len(log)
        or len(lookup) != len(log)
        or len(result) != json.loads((src / "complete.json").read_text())["samples"]
    ):
        raise ValueError("Unexpected sample count")
    write(ROOT / "regions.csv", result)
    (ROOT / "complete.json").write_text(
        json.dumps(dict(samples=len(result), source=a.job))
    )


if __name__ == "__main__":
    main()
