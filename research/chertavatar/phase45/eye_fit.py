"""An offline per-portrait probe at decoded cadence. No inference changes."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .face_report import spans
from .intervals import read, write


def features(root, capture, labels, who, mirror):
    p = root / capture
    meta = json.loads((p / "complete.json").read_text())
    if not meta.get("eye_boxes", {}).get(who):
        raise ValueError("Missing evidence of eye selection")
    observed = [
        z
        for z in map(json.loads, (p / "packets.jsonl").read_text().splitlines())
        if z["key"] == who
    ]
    study, arm = labels.split(":")
    face = root / study
    trace = json.loads((face / "complete.json").read_text())
    expected = arm + ":" + meta["source"] + ":" + meta["method"]
    if expected not in trace["arms"] or meta["blocks"] != 24 or len(observed) != 24:
        raise ValueError("Unrelated study")
    seq = []
    for i, row in enumerate(observed):
        x = np.load(p / f"{who}-{i}.npy", allow_pickle=False)
        if (
            row["block"] != i
            or x.shape[0] != 32
            or hashlib.sha256(x).hexdigest() != row["sha"]
        ):
            raise ValueError("Mismatched features")
        seq.append(x.reshape(len(x), -1).astype(np.float32))
    rows = list(read(face / f"{who}-{arm}-{int(mirror)}.csv"))
    if [int(r["t"]) for r in rows] != list(range(-1, len(seq) * 32)):
        raise ValueError("Mismatched clock")
    opening = [[float(r[k] or "nan") for k in ("left", "right")] for r in rows[1:]]
    return np.concatenate(seq), np.asarray(opening)


def predict(x, dev, eyes):
    good = np.isfinite(eyes).all(axis=1)
    if good.mean() < 0.95 or not np.isfinite(x).all() or not np.isfinite(dev).all():
        raise ValueError("Incomplete calibration series")
    scale = np.nanpercentile(eyes, 90, axis=0)
    target = (eyes[good] / scale).mean(axis=1)
    x = x[good]
    bias = x.mean(axis=0)
    x = x - bias
    # Dual ridge. The only regularizer is 10% of mean self energy.
    gram = (x @ x.T).astype(float)
    lam = np.diag(gram).mean() * 0.10
    if lam <= 0 or min(scale) <= 0:
        raise ValueError("Degenerate calibration")
    gram[np.diag_indices_from(gram)] += lam
    weights = x.T @ np.linalg.solve(gram, target - target.mean())
    return (dev - bias) @ weights + target.mean(), scale


def scores(y, estimate):
    if len(y) != len(estimate) or not np.isfinite(estimate).all():
        raise ValueError("Unaligned readout")
    good = np.isfinite(y)
    result = dict(coverage=float(good.mean()))
    if good.sum() < 3:
        raise ValueError("No test coverage")
    result["r"] = float(np.corrcoef(y[good], estimate[good])[0, 1])
    result["mae"] = np.mean(abs(y[good] - estimate[good]))
    for name, width in [("", 1), ("sustained_", 10)]:

        def positions(x, width=width):
            out = np.zeros(len(good), bool)
            for a, b in spans((x < 0.65) & good):
                if b - a >= width:
                    out[a:b] = True
            return out

        ref = positions(y)
        hit = positions(estimate)
        overlap = int((ref & hit).sum())
        result.update(
            {
                name + "true": int(ref.sum()),
                name + "pred": int(hit.sum()),
                name + "hits": overlap,
                name + "precision": overlap / max(1, hit.sum()),
                name + "recall": overlap / max(1, ref.sum()),
            }
        )
    result["eligible"] = int(
        result["coverage"] >= 0.95
        and result["r"] >= 0.75
        and min(result["precision"], result["recall"]) >= 0.7
    )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("fit")
    p.add_argument("dev")
    p.add_argument("fit_face")
    p.add_argument("dev_face")
    p.add_argument("--portraits", default="call02,call07")
    a = p.parse_args()
    root = Path(os.environ["CHERT_OUTPUT"])
    output = root / os.environ["CHERT_JOB"]
    train = json.loads((root / a.fit / "complete.json").read_text())
    test = json.loads((root / a.dev / "complete.json").read_text())
    if (
        train.get("eye_boxes") != test.get("eye_boxes")
        or train["source"] == test["source"]
        or train["matched"] != test["matched"]
        or train["matched"] != 24 * len(a.portraits.split(","))
    ):
        raise ValueError("Eye captures must match and use independent speech")
    reports = []
    for who in a.portraits.split(","):
        for mirror in (0, 1):
            x, y = features(root, a.fit, a.fit_face, who, mirror)
            dev, z = features(root, a.dev, a.dev_face, who, mirror)
            est, scale = predict(x, dev, y)
            y_test = (z / scale).mean(axis=1)
            for shift in (0, 137):
                row = scores(y_test, np.roll(est, shift))
                reports.append(dict(key=who, mirror=mirror, shift=shift, **row))
                print(
                    who,
                    mirror,
                    shift,
                    round(row["r"], 3),
                    round(row["precision"], 3),
                    round(row["recall"], 3),
                )
    write(output / "aperture.csv", reports)
    meta = dict(
        **vars(a), accepted=all(r["eligible"] for r in reports if not r["shift"])
    )
    (output / "complete.json").write_text(json.dumps(meta) + "\n")


if __name__ == "__main__":
    main()
