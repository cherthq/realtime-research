"""Private identity and exposure checks at identical timestamps."""

import argparse
import json

import numpy as np
from inputs import ROOT
from PIL import Image, ImageDraw
from score import sha


def sheet(src, cycles):
    meta = json.loads((src / "protocol.json").read_text())
    arms = meta["arms"]
    index = {
        (r["arm"], r["i"]): r["sha"]
        for r in map(json.loads, (src / "blocks.jsonl").read_text().splitlines())
    }
    base = Image.new("RGB", (len(cycles) * 320, len(arms) * 270), (18, 22, 26))
    draw = ImageDraw.Draw(base)
    for y, arm in enumerate(arms):
        for x, cycle in enumerate(cycles):
            i = 5 * cycle + 2
            rgb = np.load(src / f"{arm}-{i}.npy", allow_pickle=False)
            assert sha(rgb) == index[arm, i]
            base.paste(
                Image.fromarray(rgb[4]).resize((320, 240), Image.Resampling.LANCZOS),
                (x * 320, y * 270),
            )
            draw.text(
                (x * 320 + 8, y * 270 + 245),
                f"{arm}    {(i * 32 + 16) / 25:.2f} s",
                fill="white",
            )
    base.save(ROOT / "sheet.jpg", quality=94)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("cycles", nargs="+", type=int)
    args = p.parse_args()
    sheet(ROOT.parent / args.src, args.cycles)
