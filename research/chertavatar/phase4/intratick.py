"""Estimate two signed aperture changes per video code from past and present only.

No held-out picture or unobserved audio participates in the predictor. All labels
are generated-video measurements. The coefficients stay in memory.
"""

import argparse
import json

import numpy as np

from . import features as f
from . import other_speech
from .bearing_signals import samples
from .personal import weights

PREFIX = 128
METHODS = ("history", "current", "pooled", "stale", "shift7")
HEADS = {"both": slice(None), "cross": [0], "within": [1]}


def changes(codes, points):
    """Return rows t=2...T-1. One observation every four video ticks."""
    if (
        codes.ndim != 2
        or codes.shape[1] != 128
        or len(codes) < 3
        or points.shape != (len(codes), 2)
        or not np.isfinite(codes).all()
    ):
        raise ValueError("Expected whole, ordered codes and their two labels")
    d = np.diff(codes, axis=0)
    x = np.column_stack([d[1:], d[:-1]])
    y = np.column_stack(
        [points[2:, 0] - points[1:-1, 1], points[2:, 1] - points[2:, 0]]
    )
    return x, y


def long_call(root, job, *, pool=None):
    mask = weights(other_speech.anchor(root, job)[None])[0] if pool is None else pool
    x = np.concatenate([a @ mask for a in f.codes(root, job)]).astype(float)
    views = samples(root, job)[0]
    y = np.mean([v[:, 4] for v in views], axis=0).reshape(-1, 2)
    if len(x) != f.SAMPLES or not np.isfinite(y).all():
        raise ValueError("Missing paired landmarks on the long run")
    return x, y


def models(u, v):
    if u.shape != (PREFIX - 2, 256) or v.shape != (PREFIX - 2, 2):
        raise ValueError("Calibrate on the first 128 codes only")

    def fit(x, y):
        return f.fit(x, y, minimum=PREFIX - 2)

    w = fit(u, v)
    # The mean of the two outputs is identical to fitting the mean target.
    return {
        "history": w,
        "current": np.vstack([fit(u[:, :128], v), np.zeros((128, 2))]),
        "pooled": np.repeat(w.mean(1, keepdims=True), 2, axis=1),
        "stale": np.vstack([np.zeros((128, 2)), fit(u[:, 128:], v)]),
        "shift7": fit(u, np.roll(v, 7, axis=0)),
    }


def measure(features, labels, w):
    yield from score(features @ w, labels)


def score(estimates, labels):
    ok = np.isfinite(labels).all(axis=1)
    prediction = estimates[ok]
    true = labels[ok]
    if len(true) < 20 or not np.isfinite(prediction).all():
        raise ValueError("Incomplete or invalid motion proxy")
    for key, s in HEADS.items():
        square = float(np.sum(true[:, s] ** 2))
        residual = float(np.sum((prediction[:, s] - true[:, s]) ** 2))
        if square <= 0 or not np.isfinite(residual):
            raise ValueError("Cannot score a static or invalid signal")
        yield {
            "name": key,
            "n": len(true),
            "energy": square,
            "mse_sum": residual,
            "fraction": 1 - residual / square,
        }


def score_call(root, job, mesh, index):
    raw, gap = long_call(root, job)
    fitted = models(*changes(raw[:PREFIX], gap[:PREFIX]))
    # Match the last 463 target differences of experiment 34. The second
    # feature of the first target uses the code before its predecessor.
    long = changes(raw[f.SPLIT + f.SKIP - 1 :], gap[f.SPLIT + f.SKIP - 1 :])
    for number, item in enumerate(
        [None, *other_speech.sequences(root, job, mesh, index)]
    ):
        inputs, targets = long if item is None else changes(*item)
        for method, w in fitted.items():
            for row in measure(inputs, targets, w):
                yield {"job": job, "clip": number, "method": method, **row}


ROTATE = ("history", "long", "mixed", "rotated", "time", "varied", "centered")


def rotated(early, train, x):
    """The scoring labels and all features from the held speech stay out of fit."""
    u, v = early
    if (
        u.shape != (f.SPLIT - 2, 256)
        or v.shape != (len(u), 2)
        or len(train) != 3
        or x.shape != (26, 256)
    ):
        raise ValueError("Missing calibration, altered clips or missing outputs")
    a, b = (np.stack(c) for c in zip(*train, strict=True))
    if a.shape != (3, 26, 256) or b.shape != (3, 26, 2):
        raise ValueError("Mismatched clips")

    def fit(a, b):
        return f.fit(a, b, minimum=len(a))

    count = PREFIX - 2
    add = count - len(np.concatenate(a))
    mixed_inputs = np.concatenate([*a, u[:add]])
    mixed_labels = np.concatenate([*b, v[:add]])
    wrong_labels = np.concatenate([*np.roll(b, 1, axis=0), v[:add]])
    first = a.mean(axis=0)
    second = b.mean(axis=0)
    return {
        "history": x @ fit(u[:count], v[:count]),
        "long": x @ fit(u, v),
        "mixed": x @ fit(mixed_inputs, mixed_labels),
        "rotated": x @ fit(mixed_inputs, wrong_labels),
        "time": second,
        "varied": x @ fit(np.concatenate(a), np.concatenate(b)),
        "centered": second
        + (x - first) @ fit(np.concatenate(a - first), np.concatenate(b - second)),
    }


def crossfit(root, job, mesh, index):
    raw, gap = long_call(root, job)
    early = changes(raw[: f.SPLIT], gap[: f.SPLIT])
    clips = [changes(x, y) for x, y in other_speech.sequences(root, job, mesh, index)]
    for j, (x, target) in enumerate(clips):
        predictions = rotated(early, clips[:j] + clips[j + 1 :], x)
        for method, z in predictions.items():
            for row in score(z, target):
                yield {"job": job, "clip": j + 1, "method": method, **row}


MASKS = ("fixed", "scaled", "upper")
AMOUNTS = ("mixed", "full")


def calibrated_masks(centers):
    if centers.shape != (3, 2) or not np.isfinite(centers).all():
        raise ValueError("Opening needs stable landmarks")
    distance = float(np.linalg.norm(centers[0] - centers[1]))
    if not 10 < distance < 256:
        raise ValueError("Degenerate eye distance")
    sigma = distance * 3 / 8 / 32
    mouth = centers[2:]
    upper = centers[:2].mean(axis=0, keepdims=True)
    return np.stack(
        [weights(mouth)[0], weights(mouth, sigma)[0], weights(upper, sigma)[0]], axis=1
    )


def scale_fits(root, job, mesh, index):
    from .bearing_signals import VIEWS, references, select

    pts = select(references(root, job), "median")
    pool = calibrated_masks(np.mean([pts[k]["centers"] for k in VIEWS], axis=0))
    raw, gap = long_call(root, job, pool=pool)
    clips = list(other_speech.sequences(root, job, mesh, index, pool=pool))
    for i, variant in enumerate(MASKS):
        u, v = changes(raw[: f.SPLIT, :, i], gap[: f.SPLIT])
        first = f.SPLIT + f.SKIP - 1
        later = changes(raw[first:, :, i], gap[first:])
        speech = [changes(c[:, :, i], t) for c, t in clips]
        for j, held in enumerate(speech):
            others = speech[:j] + speech[j + 1 :]
            train, goals = (np.concatenate(col) for col in zip(*others, strict=True))
            for mode, n in zip(AMOUNTS, (PREFIX - 2 - len(train), len(u)), strict=True):
                w = f.fit(
                    np.vstack([train, u[:n]]),
                    np.vstack([goals, v[:n]]),
                    minimum=n + len(train),
                )
                yield variant, mode, j, pool[:, i], w, held, later


def scale_test(root, job, mesh, index):
    for variant, mode, j, _, w, held, later in scale_fits(root, job, mesh, index):
        for panel, (x, y) in [("different", held), ("later", later)]:
            for row in measure(x, y, w):
                yield {
                    "job": job,
                    "clip": j + 1,
                    "panel": panel,
                    "variant": variant,
                    "method": mode,
                    **row,
                }


def indices(root):
    folder = root / "unseen"
    meta = json.loads((folder / "complete.json").read_text())
    raw = [json.loads(a) for a in (folder / "records.jsonl").read_text().splitlines()]
    index = {(s["job"], s["clip"], s["i"]): s for s in raw}
    if not (
        meta["rows"]
        == len(raw)
        == len(index)
        == len(f.TRIALS) * 4 * other_speech.BLOCKS
        and not meta["release"]
        and not meta["graphs"]["eager"]
        and meta["thermal_us"] == {"HW": 0, "SW": 0}
        and all(
            len({r["source"] for r in raw if r["clip"] == i}) == 1 for i in range(4)
        )
        and len({r["source"] for r in raw}) == 4
    ):
        raise ValueError("Unpaired recording or altered material")
    return index


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--rotate", dest="run", action="store_const", const=crossfit)
    group.add_argument("--scale", dest="run", action="store_const", const=scale_test)
    p.set_defaults(run=score_call)
    run = p.parse_args().run
    from phase3.score_color import ROOT, mp

    index = indices(ROOT.parent)
    n = 0
    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh,
        (ROOT / "timesteps.jsonl").open("x") as h,
    ):
        for j in f.TRIALS:
            for record in run(ROOT.parent, j, mesh, index):
                h.write(json.dumps(record, allow_nan=False) + "\n")
                n += 1
            print(j, n, flush=True)
    (ROOT / "complete.json").write_text(
        json.dumps({"rows": n, "prefix": PREFIX, "ridge": f.RIDGE, "release": False})
    )


if __name__ == "__main__":
    main()
