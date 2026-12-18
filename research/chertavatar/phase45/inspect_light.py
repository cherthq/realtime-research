"""Build a local contact sheet from paired long rollouts. No public assets."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

from .horizon import CYCLE, FPS, TICKS, count, sample


def snapshot(sequence, i, j):
    """Recover an original sample with the correct timeline and hash."""
    trace, root = sequence
    rgb = np.load(root / f"sample-{i}.npy", allow_pickle=False)
    ticks = sample(i, len(trace))
    if (
        len(rgb) != len(ticks)
        or rgb.dtype != np.uint8
        or rgb.shape[1:] != (384, 512, 3)
        or hashlib.sha256(rgb.tobytes()).hexdigest() != trace[i]["sampled"]
    ):
        raise ValueError("Unexpected image or checksum")
    return rgb[ticks.tolist().index(j)]


def nearest(tick, n):
    i = int(tick) // TICKS
    if not 0 <= i < n:
        raise ValueError(tick)
    choices = np.concatenate(
        [sample(b, n) + TICKS * b for b in range(max(0, i - 1), min(i + 2, n))]
    )
    return int(choices[np.argmin(abs(choices - tick))])


def markers(levels, n):
    """Select uniform times plus minima and the largest adjacent changes."""
    output = {}
    if levels.shape != (2, n * TICKS) or not np.isfinite(levels).all():
        raise ValueError("Incomplete trace")
    for t in range(0, 1801, 60):
        output.setdefault(nearest(max(0, t * FPS - 1), n), [])
    for curve, label in zip(levels, ["Original", "Guard"], strict=True):
        for tick, mark in (
            (np.argmin(curve), "minimum"),
            (np.argmax(abs(np.diff(curve))) + 1, "jump"),
        ):
            output.setdefault(nearest(tick, n), []).append(f"{label} {mark.lower()}")
            for offset in (-FPS * 5, FPS * 5):
                if 0 <= tick + offset < n * TICKS:
                    output.setdefault(nearest(tick + offset, n), [])
    return sorted(output.items())


def number_series(root, name):
    if not re.fullmatch(r"[a-z0-9_-]+", name):
        raise ValueError("Unexpected run ID")
    src = root / name
    p = json.loads((src / "protocol.json").read_text())
    rows = [json.loads(s) for s in (src / "blocks.jsonl").read_text().splitlines()]
    if (
        not (src / "complete.json").is_file()
        or len(rows) != count(1800)
        or any(
            r["i"] != i or r["portrait"] != p["portrait"] for i, r in enumerate(rows)
        )
        or not re.fullmatch(r"call\d\d", p["portrait"])
    ):
        raise ValueError("Incomplete trajectory")
    return p, (rows, src)


def pair(root, names, out, *, clips=False):
    from PIL import Image

    (p, a), (q, b) = (number_series(root, name) for name in names)
    if (
        any(
            q[k] != p[k]
            for k in (
                "portrait",
                "seed",
                "steps",
                "mode",
                "style",
                "pcm",
                "cycle",
                "blocks",
            )
        )
        or p.get("guard", "plain") != "plain"
        or q.get("guard") != "weak"
    ):
        raise ValueError("Not a valid comparison")
    n = count(1800)
    value = np.stack([np.concatenate([x["light"] for x in r]) for r, _ in (a, b)])
    reference = np.median(value[0, : CYCLE * TICKS])
    if reference < 10:
        raise ValueError("Invalid baseline")
    level = value / reference
    slides = []
    times = dict(markers(level, n))
    changed = [i for i, row in enumerate(b[0]) if row.get("actions", 0)]
    if changed:
        at = changed[0] * TICKS
        times.setdefault(nearest(at, n), []).append("First correction")
        for seconds in [-3, -1, 1, 3, 8, 15, 30]:
            if 0 <= at + seconds * FPS < n * TICKS:
                times.setdefault(nearest(at + seconds * FPS, n), [])
    videos = []
    if clips:
        from .review_video import movies

        videos = list(movies(a, b, p, out))
    for tick, labels in sorted(times.items()):
        i, j = divmod(tick, TICKS)
        pics = [snapshot(seq, i, j) for seq in (a, b)]
        name = f"{names[0]}-{tick}.jpg"
        Image.fromarray(np.concatenate(pics, axis=1)).save(
            out / name, quality=91, subsampling=0
        )
        slides.append(
            dict(
                tick=tick,
                reason=labels,
                percent=np.rint(level[:, tick] * 100).astype(int).tolist(),
                image=name,
            )
        )
    return dict(
        names=names,
        person=p["portrait"],
        seed=p["seed"],
        mode=p["mode"],
        slides=slides,
        clips=videos,
        interventions=len(changed),
        trace=np.rint(level.reshape(2, n, TICKS).min(axis=-1) * 100)
        .astype(int)
        .tolist(),
        dark=((level < 0.5).sum(axis=1) / FPS).tolist(),
        black=((level < 0.1).sum(axis=1) / FPS).tolist(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", action="store_true")
    parser.add_argument("pairs", nargs="+")
    args = parser.parse_args()
    root = Path(os.environ["CHERT_OUTPUT"])
    out = root / os.environ["CHERT_JOB"]
    data = [pair(root, s.split(":"), out, clips=args.clips) for s in args.pairs]
    if len({d["names"][0] for d in data}) != len(data):
        raise ValueError("Duplicate timecourse")
    chart = json.dumps(data, allow_nan=False, separators=(",", ":"))
    (out / "data.js").write_text("const cases = " + chart + ";\n")
    (out / "complete.json").write_text(
        json.dumps(
            {
                "jobs": args.pairs,
                "images": sum(len(d["slides"]) for d in data),
                "sha256": hashlib.sha256(chart.encode()).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
