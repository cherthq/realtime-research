"""Characterize rare changes in highly saturated areas on the sampled RGB grid."""

import argparse
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .design import TRANSFER
from .horizon import count, sample
from .intervals import write
from .posture import visible


def patches(rgb):
    if rgb.shape != (384, 512, 3) or rgb.dtype != np.uint8:
        raise ValueError("Unexpected raster")
    r, g, b = rgb[2::4, 2::4].astype(np.int16).transpose(2, 0, 1)
    result = []
    for a, q in ((g, r), (r, g), (b, r)):
        active = (a >= 192) & (a - q >= 96)
        result.extend((active.mean(), active[24:72, 32:96].mean()))
    return np.array(result)


def stack(d, i, rows):
    y = np.load(d / f"sample-{i}.npy", allow_pickle=False)
    if (
        rows[i]["i"] != i
        or len(y) != len(sample(i, len(rows)))
        or hashlib.sha256(y.tobytes()).hexdigest() != rows[i]["sampled"]
    ):
        raise ValueError("Invalid saved pixels")
    return y


def summarize(t, levels):
    if len(t) != len(levels) or levels.shape[1] != 6 or not np.isfinite(levels).all():
        raise ValueError("Wrong color observation count")
    warm = t < 800
    if not (warm.any() and (~warm).any()) or (np.diff(t) <= 0).any():
        raise ValueError("Need unique and ordered frame positions")
    rows = []
    for j, v in enumerate(levels.T):
        band = ("green", "red", "blue")[j // 2]
        section = ("all", "central")[j % 2]
        start = np.max(v[warm])
        peak = np.max(v[~warm])
        at = t[(v == peak) & ~warm][0]
        for pct in (0.25, 0.5, 1.0):
            hit = (v - start) > pct / 100
            for period, mask in [
                ("later", ~warm),
                ("early", ~warm & (t < 800 + 7500)),
                ("end", t >= t[-1] + 1 - 7500),
            ]:
                n = int(mask.sum())
                k = int((hit & mask).sum())
                rows.append(
                    dict(
                        band=band,
                        area=section,
                        pp=pct,
                        period=period,
                        n=n,
                        hits=k,
                        fraction=k / n,
                        start=start,
                        peak=peak,
                        at=int(at),
                    )
                )
    return rows


def case(args):
    from PIL import Image

    who, trial, paths, output = args
    n = count(900 if trial == "mix" else 1800)
    marks = np.array([t for t in range(2, n * 32, 8) if visible(t)])
    configs = []
    tables = {}
    top = []
    rows = []
    for arm, path in paths.items():
        meta = json.loads((path / "protocol.json").read_text())
        stats = json.loads((path / "complete.json").read_text())
        want = (
            "whole" if arm == "w" else "fast",
            2 if arm == "d" else 4,
            "weak" if arm == "x" else "plain",
        )
        if (
            (meta["mode"], meta["steps"], meta["guard"]) != want
            or meta["portrait"] != who
            or bool(meta.get("mixture", False)) != (trial == "mix")
            or stats["samples"] != n
            or not stats["recorded"]
        ):
            raise ValueError("Invalid comparison")
        configs.append((meta["seed"], meta["pcm"], stats["recorded"]))
        records = [
            json.loads(x) for x in (path / "blocks.jsonl").read_text().splitlines()
        ]
        if len(records) != n:
            raise ValueError("Missing frames")
        tables[arm] = records
        t = []
        measurements = []
        for i in range(n):
            y = stack(path, i, records)
            for j, pic in zip(sample(i, n), y, strict=True):
                k = 32 * i + int(j)
                if k % 8 == 2 and visible(k):
                    t.append(k)
                    measurements.append(patches(pic))
        if not np.array_equal(marks, t):
            raise ValueError("Biased timeline")
        scores = summarize(marks, np.stack(measurements))
        top.append(scores[0]["at"])
        rows.extend(dict(trial=trial, key=who, arm=arm, **s) for s in scores)
    if len(set(configs)) != 1:
        raise ValueError("Inconsistent paired story")
    sheets = []
    for k in top:
        i, r = divmod(k, 32)
        j = list(sample(i, n)).index(r)
        sheets.append(
            np.concatenate(
                [stack(d, i, tables[m])[j] for m, d in paths.items()], axis=1
            )
        )
    Image.fromarray(np.concatenate(sheets)).save(
        output / (who + ".jpg"), quality=96, subsampling=0
    )
    return rows


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path)
    p.add_argument("--mixed", action="store_true")
    a = p.parse_args()
    tag = "mix" if a.mixed else "long"
    jobs = []
    for who in TRANSFER:
        paths = {
            arm: (
                (a.reference or ROOT.parent)
                if tag == "long" and arm == "c"
                else ROOT.parent
            )
            / (tag + arm + who[-2:])
            for arm in ("cx" if a.mixed else "wcd")
        }
        jobs.append((who, tag, paths, ROOT))
    with get_context("spawn").Pool(4) as pool:
        rows = [r for group in pool.map(case, jobs) for r in group]
    write(ROOT / "areas.csv", rows)
    (ROOT / "complete.json").write_text(json.dumps(dict(trial=tag, rows=len(rows))))


if __name__ == "__main__":
    main()
