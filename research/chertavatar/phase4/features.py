"""Read changes in expression from 128 channels of the frozen video VAE.

No inference inputs from a second portrait, no render from the future and no
additional camera data. During fitting, held-out labels never set centering,
scales, hyperparameters, sampling positions or missing predictions.
"""

import argparse
import hashlib
import json

import numpy as np

from .bearing_signals import VIEWS, references, samples, select
from .propagation_design import TRIALS

TARGETS = {"iris": (0, 1), "turn": (2, 3), "gap": (4,), "lid": (5,)}
REGIONS = ("eyes", "nose", "lips", "wall", "all")
RIDGE = 0.18
SAMPLES = 960
SPLIT = 480
SKIP = 16
SHAPE = (128, 4, 12, 16)


def latent(raw):
    """Recover a stored tensor without requiring CUDA or PyTorch."""
    units = int(np.prod(SHAPE))
    if len(raw) == 2 * units:
        # Little-endian BF16 is the upper 16 bits of a float32.
        x = (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4")
    elif len(raw) == 4 * units:
        x = np.frombuffer(raw, dtype="<f4")
    else:
        raise ValueError("Bad latent extent")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite latent")
    return x.reshape(SHAPE).transpose(1, 0, 2, 3)


def masks(centers):
    """Fixed once from the warm-up, independent of the scored motion."""
    if centers.shape != (3, 2) or not np.isfinite(centers).all():
        raise ValueError("Require eye and mouth centers")
    if not ((centers >= 0).all() and (centers < [512, 384]).all()):
        raise ValueError("Face outside the decoded image")
    y, x = np.mgrid[0:12, 0:16] + 0.5

    def kernel(u):
        dx, dy = u / 32
        return np.exp(-((x - dx) ** 2 + (y - dy) ** 2) / (2 * 0.88**2))

    a, b, m = centers
    stack = np.stack(
        [
            kernel(a) + kernel(b),
            kernel(0.25 * (a + b) + 0.5 * m),
            kernel(m),
            kernel(np.array([48, 48])),
            np.ones_like(x),
        ]
    )
    return stack / stack.sum(axis=(1, 2), keepdims=True)


def labels(views):
    if (
        len(views) != 2
        or views[0].shape != views[1].shape
        or views[0].shape[1:] != (6,)
    ):
        raise ValueError("Need paired six-component measurements")
    # Require both views and both sparse time samples for each label. An
    # intersecting blink invalidates only the iris column, never the mouth.
    pair = (views[0] + views[1]) * 0.5
    return pair.reshape(-1, 2, 6).mean(axis=1)


def codes(root, job):
    path = root / "propagate"
    verified = [json.loads(s) for s in (path / "inputs.jsonl").read_text().splitlines()]
    index = {x["i"]: x for x in verified if x["job"] == job}
    if len(verified) != 960 or len(index) != 240:
        raise ValueError("Need the verified trajectory")
    for i in range(240):
        raw = (path / f"{job}-{i}.bin").read_bytes()
        if hashlib.sha256(raw).hexdigest() != index[i]["source"]:
            raise ValueError("State changed")
        yield latent(raw).reshape(4, 128, -1)


def features(root, job):
    poses = select(references(root, job), "median")
    centers = np.mean([poses[side]["centers"] for side in VIEWS], axis=0)
    w = masks(centers).reshape(len(REGIONS), -1).astype(np.float32)
    goal = labels(samples(root, job)[0])
    a = [item @ w.T for item in codes(root, job)]
    return np.concatenate(a).astype(float), goal


def design(x, y):
    if x.ndim != 3 or x.shape[1:] != (128, len(REGIONS)) or y.shape != (len(x), 6):
        raise ValueError("Need matching channels, masks and labels")
    return np.diff(x, axis=0), np.diff(y, axis=0)


def fit(x, y, *, minimum=None):
    """Uncentered differences give zero output for identical consecutive states."""
    if x.ndim != 2 or y.ndim != 2 or not len(x) or len(x) != len(y):
        raise ValueError("Unpaired training data")
    ok = np.isfinite(y).all(axis=1)
    x, y = x[ok].astype(float), y[ok].astype(float)
    if (
        len(x) < (x.shape[1] if minimum is None else minimum)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Insufficient finite design")
    scale = np.sqrt(np.mean(x * x, axis=0)).clip(1e-7)
    u = x / scale
    gram = u.T @ u
    coef = np.linalg.solve(gram + RIDGE * len(x) * np.eye(gram.shape[0]), u.T @ y)
    return coef / scale[:, None]


def score(test, observed, w):
    ok = np.isfinite(observed).all(axis=1)
    pred = (test @ w)[ok]
    y = observed[ok]
    norm = float(np.sum(y * y))
    if not np.isfinite(pred).all() or norm < 1e-9 or len(y) < 60:
        raise ValueError("No reliable test signal")
    rms = lambda a: float(np.sqrt((a * a).mean()))
    return {
        "n": len(y),
        "error": rms(pred - y),
        "level": rms(y),
        "fraction": float(1 - np.sum((pred - y) ** 2) / norm),
        "alignment": float(
            (y * pred).sum() / max(1e-12, np.linalg.norm(y) * np.linalg.norm(pred))
        ),
    }


def run(data):
    if set(data) != set(TRIALS) or any(len(x) != SAMPLES for x, y in data.values()):
        raise ValueError("Missing portrait or changed schedule")
    deltas = {k: design(x, y) for k, (x, y) in data.items()}
    for key, (u, v) in deltas.items():
        for mode in ("transfer", "same", "wrongTime"):
            if mode == "same":
                x, y = u[: SPLIT - 1], v[: SPLIT - 1]
                a, b = u[SPLIT + SKIP :], v[SPLIT + SKIP :]
            else:
                x = np.concatenate([k for j, (k, _) in deltas.items() if j != key])
                y = np.concatenate(
                    [
                        np.roll(k, 73, axis=0) if mode == "wrongTime" else k
                        for j, (_, k) in deltas.items()
                        if j != key
                    ]
                )
                a, b = u, v
            for i, region in enumerate(REGIONS):
                for target, cols in TARGETS.items():
                    coefficient = fit(x[:, :, i], y[:, cols])
                    yield {
                        "job": key,
                        "mode": mode,
                        "case": region,
                        "name": target,
                        **score(a[:, :, i], b[:, cols], coefficient),
                    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    from inputs import ROOT

    batch = {job: features(ROOT.parent, job) for job in TRIALS}
    count = 0
    with (ROOT / "readout.jsonl").open("x") as stream:
        for row in run(batch):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            count += 1
    (ROOT / "complete.json").write_text(
        json.dumps(
            {
                "rows": count,
                "ridge": RIDGE,
                "samples": SAMPLES,
                "split": SPLIT,
                "gap": SKIP,
                "release": False,
            }
        )
    )


if __name__ == "__main__":
    main()
