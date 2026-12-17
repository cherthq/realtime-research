"""Sparse colour and contrast measurements independent of the latent guard.

Evaluate all prespecified clock samples, including frames without a detected
face. The proxy is the displacement of the mean RGB vector after removing
its achromatic component. It is sensitive to strong colour casts even if
overall brightness is steady. It also reacts to changes in composition.
"""

import argparse
import hashlib
import json

import numpy as np

from .horizon import CYCLE, sample
from .intervals import write


def feature(images):
    if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8:
        raise ValueError("Expect a batch of RGB frames")
    # Sample a regular grid, avoiding a second full size floating point image.
    a = images[:, 1::4, 1::4].astype(np.float32).reshape(len(images), -1, 3)
    high = a.mean(axis=1)
    color = high - high.mean(axis=1, keepdims=True)
    return np.column_stack((high.mean(axis=1), a.mean(axis=2).std(axis=1), color))


def shifts(a):
    if not np.isfinite(a).all() or a.ndim != 2 or a.shape[1] != 5 or len(a) < 4 * CYCLE:
        raise ValueError("Incomplete first cycle")
    reference = a[np.arange(len(a)) % (4 * CYCLE)]
    bias = a - reference
    return np.column_stack(
        (a[:, 0], a[:, 1], bias[:, :2], np.sqrt(np.square(bias[:, 2:]).mean(1)))
    )


def uniform(src, rows):
    values = []
    for i, row in enumerate(rows):
        y = np.load(src / f"sample-{i}.npy", allow_pickle=False)
        if row["i"] != i or hashlib.sha256(y.tobytes()).hexdigest() != row["sampled"]:
            raise ValueError("Invalid frame source")
        ts = sample(i, len(rows))
        z = y[ts % 8 == 2]
        if len(z) != 4:
            raise ValueError("Unmatched phase")
        values.append(feature(z))
    return shifts(np.vstack(values))


def summarize(name, v):
    # Do not include the four self-comparisons per block in cycle zero.
    x = v[4 * CYCLE :]
    s = {"run": name, "n": len(x)}
    for key, vals in zip(
        ("rgb", "contrast", "abs_rgb_delta", "abs_contrast_delta", "cast"),
        [x[:, 0], x[:, 1], abs(x[:, 2]), abs(x[:, 3]), x[:, 4]],
        strict=True,
    ):
        for q in (5, 50, 95, 99, 100):
            s[f"{key}_{q}"] = round(float(np.percentile(vals, q)), 4)
    for k in (8, 12, 16):
        s[f"cast_above_{k}"] = int((x[:, 4] > k).sum())
    return s


def main():
    from inputs import ROOT

    from .drift import validate

    p = argparse.ArgumentParser()
    p.add_argument("sources", nargs="+")
    args = p.parse_args()
    if len(set(args.sources)) != len(args.sources):
        raise ValueError("Duplicate source")
    records = []
    for job in args.sources:
        src = ROOT.parent / job
        _, _, rows = validate(src)
        v = uniform(src, rows)
        record = summarize(job, v)
        records.append(record)
        np.save(ROOT / f"{job}.npy", v, allow_pickle=False)
        print(job, record["cast_99"], record["cast_above_12"])
    write(ROOT / "tones.csv", records)
    (ROOT / "complete.json").write_text(json.dumps({"jobs": args.sources}))


if __name__ == "__main__":
    main()
