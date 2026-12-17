"""Can an observed low eyelid be predicted before decoding?

A small diagnostic on completed clean codes, learned only on early *generated*
samples. Neither the diffusion network nor decoder sees any labels or edits.
One target per code and a full cycle gap between fit and evaluation.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .boundary import load
from .intervals import write

TRAIN = 32 * 100  # 100 codes per repeated input cycle
TEST = 33 * 100
RIDGE = 0.1


def taps(box, side):
    x, y, span = box
    rows, cols = np.indices((12, 16)) * 32 + 16
    dx = (abs(cols - x) - 0.32 * span) / max(17.0, 0.23 * span)
    dy = (rows - y) / max(13.0, 0.14 * span)
    rank = dx**2 + dy**2
    if side:
        rank = np.roll(rank, 8, axis=1)
    return np.argsort(rank.ravel(), kind="stable")[:8]


def features(root, source, truth):
    import torch

    src, sample = root / source, root / truth
    cfg = json.loads((src / "protocol.json").read_text())
    box = json.loads((root / "regions/regions.json").read_text())[cfg["portrait"]][
        "region"
    ]
    if not cfg["boundaries"] or cfg["seconds"] != 1800:
        raise ValueError("Missing long trajectory")
    rows, track = [
        [json.loads(z) for z in (d / "blocks.jsonl").read_text().splitlines()]
        for d in (src, sample)
    ]
    if not all(
        x["i"] == y["i"] == i and x["sha"] == y["sha"]
        for i, (x, y) in enumerate(zip(rows, track, strict=True))
    ):
        raise ValueError("Unpaired sources")
    path = root / ("drift" + truth[4:]) / (truth + ".csv")
    t = np.genfromtxt(path, delimiter=",", names=True)
    cur = t[(t["j"] % 8 == 2) & (t["i"] < len(rows) - 1)]
    if not np.array_equal(cur["i"] * 4 + cur["j"] // 8, np.arange((len(rows) - 1) * 4)):
        raise ValueError("Aperture and code clocks differ")
    keep = np.array([np.asarray(a["light"])[2::8] for a in rows[:-1]]).ravel()
    good = (cur["ok"] == 1) & (keep >= np.median(keep[:100]) * 0.5)
    opening = 0.5 * (cur["left"] + cur["right"])
    opening /= np.nanmedian(opening[:100][good[:100]])
    good &= np.isfinite(opening)
    idx = np.r_[taps(box, False), taps(box, True)]
    if len(set(idx)) != len(idx):
        raise ValueError("Overlapping patch controls")
    codes = []
    torch.set_num_threads(1)
    for i in range(1, len(rows)):
        z = load(src, i, rows[i])["previous"][0]
        if tuple(z.shape) != (1, 128, 4, 12, 16):
            raise ValueError("Wrong code shape")
        x = z[0].permute(1, 2, 3, 0).reshape(4, 192, 128).float().numpy()
        codes.append(x[:, idx] - x.mean(1, keepdims=True))
    inputs = np.concatenate(codes).astype(float)
    return opening, good, inputs


def fit(x, target, good, length=TRAIN):
    if len(x) != len(target) or len(good) != len(x):
        raise ValueError("Misaligned series")
    use = good & (np.arange(len(good)) < length)
    if use.sum() < length // 2:
        raise ValueError("Insufficient calibration observations")
    mean = x[use].mean(axis=0)
    offset = target[use].mean()
    design = x[use] - mean
    lhs = design.T @ design
    lhs[np.diag_indices_from(lhs)] += RIDGE * np.mean(np.diag(lhs))
    slope = np.linalg.solve(lhs, design.T @ (target[use] - offset))
    return slope, offset - mean @ slope


def analyze(name, x, y, good, area):
    # A wrong-time target preserves the exact repeated audio phase.
    w, b = fit(x, y, good)
    pred = x @ w + b
    for shift in (0, 100):
        t = np.arange(TEST, len(good) - shift)
        t = t[good[t] & good[t + shift]]
        goal, estimate = y[t + shift], pred[t]
        positive, actual = estimate < 0.70, goal < 0.70
        h = int(sum(positive & actual))
        yield {
            "source": name,
            "area": area,
            "shift": shift,
            "valid": len(t),
            "r": np.corrcoef(estimate, goal)[0, 1],
            "mae": np.mean(abs(estimate - goal)),
            "null_mae": np.mean(abs(np.median(y[:TRAIN][good[:TRAIN]]) - goal)),
            "predicted": int(positive.sum()),
            "low": int(actual.sum()),
            "both": h,
            "precision": h / max(1, sum(positive)),
            "recall": h / max(1, sum(actual)),
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sources", nargs="+", help="trajectory:labels")
    args = p.parse_args()
    root = Path(os.environ["CHERT_OUTPUT"])
    dest = root / os.environ["CHERT_JOB"]
    results = []
    for spec in args.sources:
        name, label = spec.split(":")
        y, good, z = features(root, name, label)
        for i, area in enumerate(["eye", "displaced"]):
            x = z[:, i * 8 : i * 8 + 8].reshape(len(y), -1)
            results.extend(analyze(name, x, y, good, area))
        print(name, len(y), int(sum(good)), round(results[-4]["r"], 4))
    write(dest / "readout.csv", results)
    (dest / "complete.json").write_text(
        json.dumps({**vars(args), "rows": len(results)})
    )


if __name__ == "__main__":
    main()
