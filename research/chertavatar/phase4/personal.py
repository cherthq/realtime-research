"""Separate shifting position from portrait-specific readout on simulated clips."""

import argparse
import json

import numpy as np

from . import features as f
from .bearing_signals import VIEWS, references, samples, select

PREFIX = (32, 128, 480)
REGIONS = ("fixed", "lag", "wide", "wall")
MODES = ("foreign", "early", "adjusted", "wrongTime")
HELD = slice(f.SPLIT + f.SKIP, None)


def lagged(anchor, observed):
    """Use the last displayed center from a block completed before either code.

    The first and second representations in the difference use the same
    coordinates. We cannot include a current measurement in the predictor.
    """
    if observed.shape != (len(observed), 2):
        raise ValueError("Mouth centers must form a time sequence")
    i = np.arange(len(observed) - 1)
    last = i // 4 * 4 - 1
    legal = last >= 0
    p = observed[np.maximum(last, 0)]
    return np.where((legal & np.isfinite(p).all(1))[:, None], p, anchor)


def weights(center, width=0.88):
    y, x = np.mgrid[0:12, 0:16] + 0.5
    d = ((np.stack((x, y), -1).reshape(1, -1, 2) - center[:, None, :] / 32) ** 2).sum(
        -1
    )
    v = np.exp(-0.5 * d / width**2)
    return (v / v.sum(-1, keepdims=True)).astype(np.float32)


def batch(root, job):
    poses = select(references(root, job), "median")
    start = np.mean([poses[k]["centers"][2] for k in VIEWS], axis=0)
    views, _, frames = samples(root, job)
    landed = np.asarray(
        [
            np.mean([r[k]["centers"][2] for k in VIEWS], axis=0)
            if all(r[k] for k in VIEWS)
            else [np.nan, np.nan]
            for r in frames[1::2]
        ]
    )
    m = lagged(start, landed)
    y = f.labels(views)[:, 4:5]
    if not np.isfinite(y).all():
        raise ValueError("Gap calibration needs both views on every sample")
    raw = np.concatenate(list(f.codes(root, job)), axis=0)
    lookup = {
        "fixed": weights(start[None]),
        "lag": weights(m),
        "wide": weights(start[None], 1.55),
        "wall": weights(np.asarray([[48.0, 48.0]])),
    }
    x = np.diff(raw, axis=0)
    out = {}
    for name, w in lookup.items():
        out[name] = (x @ w[..., None]).squeeze(-1).astype(float)
    return out, np.diff(y, axis=0), np.linalg.norm(m - start, axis=1)


def models(a, b, u, v, n):
    x, y = u[: n - 1], v[: n - 1]
    coef = f.fit(a, b)
    return {
        "foreign": coef,
        "early": f.fit(x, y, minimum=24),
        "adjusted": coef + f.fit(x, y - x @ coef, minimum=24),
        "wrongTime": f.fit(x, np.roll(y, n // 4, axis=0), minimum=24),
    }


def run(data):
    for job, (d, target, dist) in data.items():
        for zone in REGIONS:
            x = d[zone]
            other = [k for k in f.TRIALS if k != job]
            # Same early 480 indices on other portraits, not the later
            # repetitions of the held-out utterances.
            a = np.concatenate([data[k][0][zone][: f.SPLIT - 1] for k in other])
            b = np.concatenate([data[k][1][: f.SPLIT - 1] for k in other])
            for n in PREFIX:
                for mode, w in models(a, b, x, target, n).items():
                    yield {
                        "job": job,
                        "case": zone,
                        "mode": mode,
                        "prefix": n,
                        "drift": float(np.median(dist[HELD])),
                        **f.score(x[HELD], target[HELD], w),
                    }


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    from inputs import ROOT

    data = {j: batch(ROOT.parent, j) for j in f.TRIALS}
    estimates = list(run(data))
    with (ROOT / "probe.jsonl").open("x") as h:
        for row in estimates:
            h.write(json.dumps(row, allow_nan=False) + "\n")
    (ROOT / "complete.json").write_text(
        json.dumps(
            {
                "rows": len(estimates),
                "release": False,
                "split": f.SPLIT,
                "ridge": f.RIDGE,
                "gap": f.SKIP,
                "prefix": PREFIX,
            }
        )
    )


if __name__ == "__main__":
    main()
