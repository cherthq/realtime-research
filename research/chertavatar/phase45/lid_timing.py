"""Readout timing sensitivity. A later code is an offline ceiling, never a controller."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .intervals import write
from .ocular import TEST, TRAIN, features, fit


def inputs(codes, when):
    if when == "now":
        return codes
    if when in ("next", "before"):
        return np.roll(codes, -1 if when == "next" else 1, axis=0)
    if when not in ("past_pair", "future_pair"):
        raise ValueError("Unknown temporal probe")
    other = inputs(codes, "before" if when == "past_pair" else "next")
    return np.concatenate([codes, other], axis=1)


def check(y, pred, available, left, pair):
    if len(y) < left + 3:
        raise ValueError("Need an interval after fitting")
    t = np.arange(left + 1, len(y) - 1)
    good = available[t] & available[t - 1]
    t = t[good]
    ref, alarm = y < 0.70, pred < 0.70
    choose = t[alarm[t] & (alarm[t - 1] if pair else True)]
    goal = t[ref[t] & (ref[t - 1] if pair else True)]
    hits = np.intersect1d(choose, goal)
    return {
        "consecutive": int(pair),
        "valid": len(t),
        "r": np.corrcoef(y[t], pred[t])[0, 1],
        "mae": np.mean(abs(pred[t] - y[t])),
        "predicted": len(choose),
        "low": len(goal),
        "hits": len(hits),
        "precision": len(hits) / max(1, len(choose)),
        "recall": len(hits) / max(1, len(goal)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sources", nargs="+")
    p.add_argument("--apply", help="Training run. No fitting on test trajectory.")
    a = p.parse_args()
    root = Path(os.environ["CHERT_OUTPUT"])
    dest = root / os.environ["CHERT_JOB"]
    results = []
    for spec in a.sources:
        name, truth, bank = spec.split(":")
        y, good, z = features(root, name, truth)
        values = z[:, :8].reshape(len(y), -1)
        # Never permit a shift to access the tail inside the fitting points.
        good[0] = good[-1] = False
        for when in ("now", "before", "next", "past_pair", "future_pair"):
            key = bank + "-" + when + ".npz"
            x = inputs(values, when)
            if a.apply:
                with np.load(root / a.apply / key) as data:
                    w, b = data["w"], data["b"]
            else:
                w, b = fit(x, y, good, TRAIN - 1)
                with (dest / key).open("xb") as f:
                    np.savez(f, w=w, b=b)
            prediction = x @ w + b
            for pair in (False, True):
                results.append(
                    {
                        "job": name,
                        "origin": bank,
                        "features": when,
                        **check(y, prediction, good, 0 if a.apply else TEST, pair),
                    }
                )
            print(name, when, round(results[-1]["r"], 3))
    write(dest / "readout.csv", results)
    (dest / "complete.json").write_text(json.dumps({**vars(a), "rows": len(results)}))


if __name__ == "__main__":
    main()
