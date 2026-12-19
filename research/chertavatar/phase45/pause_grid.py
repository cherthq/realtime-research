"""Disentangle parted lips from motion in the two-resolution follow-up."""

import argparse
import json

import numpy as np

from .detail import NORM, TRANSFER, material
from .face_report import rms, spans
from .intervals import write


def interior(db):
    """Same 17-tick window as the primary analysis. Never cross a speech boundary."""
    if db.shape != (768,) or not np.isfinite(db).all():
        raise ValueError("Need the 24 mixed blocks")
    return np.convolve((db == -180).astype(int), np.ones(17), mode="same") == 17


def motion(gap, quiet, voiced):
    if not (
        gap.shape == quiet.shape == voiced.shape == (768,)
        and np.isfinite(gap).all()
        and quiet.dtype == voiced.dtype == np.bool_
        and not (quiet & voiced).any()
        and quiet.any()
        and voiced.any()
    ):
        raise ValueError("Missing matched support")
    out = {}
    for label, mask in (("pause", quiet), ("voice", voiced)):
        obs = gap[mask]
        out[label + "_ticks"] = len(obs)
        out[label + "_median"] = np.median(obs)
        for i in (4, 8, 12, 16):
            out[f"{label}_ms{i}"] = int((obs > i / 100).sum()) * 40
        for lag in (1, 2, 4):
            cover = (
                np.convolve(mask.astype(int), np.ones(lag + 1), mode="valid") == lag + 1
            )
            mag = np.abs(gap[lag:] - gap[:-lag])[cover]
            if not len(mag):
                raise ValueError("No within-region pairs")
            out[f"{label}_pairs{lag}"] = len(mag)
            out[f"{label}_mean{lag}"] = mag.mean()
            out[f"{label}_p95_{lag}"] = np.percentile(mag, 95)
    return out


def film(src, key, indices, path):
    from PIL import Image, ImageDraw

    # Each row uses the same tick in all three arms, even if no mouth is open.
    sheets = Image.new("RGB", (3 * 512, 404 * len(indices)), (16, 19, 21))
    pen = ImageDraw.Draw(sheets)
    for col, (arm, name) in enumerate(NORM.items()):
        blocks = set(int(i // 32) for i in indices)
        picks = {}
        for r, y in material(src / name, key):
            if r["i"] in blocks:
                picks[r["i"]] = y
        for j, i in enumerate(indices):
            y = picks[i // 32][i % 32]
            x0, y0 = col * 512, j * 404
            pen.text((x0 + 7, y0 + 3), f"{arm}     {i * 40} ms", fill="white")
            sheets.paste(Image.fromarray(y), (x0, y0 + 20))
    sheets.save(path, quality=96, subsampling=0)


def main():
    from inputs import ROOT
    from .sequence import series

    p = argparse.ArgumentParser()
    p.add_argument("source", default="detailmesh", nargs="?")
    a = p.parse_args()
    src = ROOT.parent / a.source
    db = rms(series(src, 24))
    quiet = interior(db)
    voiced = db >= -36
    first, last = max(spans(quiet), key=lambda r: r[1] - r[0])
    if last - first < 5:
        raise ValueError("No long pause")
    ix = np.linspace(first, last - 1, 5).round().astype(int)
    rows = []
    for key in TRANSFER:
        for arm in NORM:
            for flip in (0, 1):
                path = src / f"{key}-{arm}-{flip}.csv"
                x = np.genfromtxt(path, delimiter=",", names=True)
                if not np.array_equal(x["t"], np.arange(-1, 768)) or not x["ok"].all():
                    raise ValueError(f"Incomplete {path.name}")
                rows.append(
                    dict(
                        key=key,
                        arm=arm,
                        mirror=flip,
                        **motion(x["gape"][1:], quiet, voiced),
                    )
                )
        film(src.parent, key, ix, ROOT / f"{key}.jpg")
    write(ROOT / "gaps.csv", rows)
    (ROOT / "complete.json").write_text(
        json.dumps(
            dict(rows=len(rows), indices=ix.tolist(), ranges=spans(quiet)), default=int
        )
    )


if __name__ == "__main__":
    main()
