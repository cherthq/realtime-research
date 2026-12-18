"""Post hoc colour and highlight checks for the public renderer workload."""

import argparse
import json
from pathlib import Path

import numpy as np

from .colors import feature
from .external import ticks
from .external_read import read, samples
from .intervals import write


def channels(frame):
    props = feature(frame[None])[0]
    # Near-white in every channel is separate from strong single-channel saturation.
    rgb = frame[1::4, 1::4]
    return np.r_[
        props, (rgb.min(axis=-1) >= 250).mean(), (rgb.max(axis=-1) >= 250).mean()
    ]


def sample_track(src, item, blocks):
    selected = [
        (t, channels(frame))
        for t, frame in samples(src, item, blocks, True)
        if t % 4 == 0
    ]
    time = np.array([t for t, _ in selected])
    scheduled = ticks(item)[1]
    if not np.array_equal(time, scheduled[scheduled % 4 == 0]):
        raise ValueError("Different sampling grid")
    return time, np.stack([x for _, x in selected])


def compare(x, ref):
    if ref.shape != (7,) or x.ndim != 2 or x.shape[1] != 7 or ref[0] <= 0 or not len(x):
        raise ValueError("Invalid opening or frame sample")
    if not np.isfinite(x).all() or not np.isfinite(ref).all():
        raise ValueError("Nonfinite sample")
    away = np.sqrt(np.square(x[:, 2:5] - ref[2:5]).mean(axis=1))
    light = x[:, 0] / ref[0]
    white = x[:, 5] - ref[5]
    saturation = x[:, 6] - ref[6]
    result = dict(
        samples=len(x),
        below_half=int((light < 0.5).sum()),
        above_150=int((light > 1.5).sum()),
        above_125=int((light > 1.25).sum()),
        above_175=int((light > 1.75).sum()),
        pale=int((white > 0.10).sum()),
        hot=int((saturation > 0.10).sum()),
        light_p95=np.quantile(light, 0.95),
        white_p95=np.quantile(white, 0.95),
        away_p95=np.quantile(away, 0.95),
        away_max=away.max(),
        color_10=int((away > 10).sum()),
        color_20=int((away > 20).sum()),
        color_30=int((away > 30).sum()),
    )
    return result


def run(root, jobs):
    for batch in zip(*(read(root / j) for j in jobs), strict=True):
        meta = batch[0][1]
        times, arrays = [], []
        for job, (_, item, blocks) in zip(jobs, batch, strict=True):
            if item != meta:
                raise ValueError("Mismatched case")
            ts, arr = sample_track(root / job, item, blocks)
            if times and not np.array_equal(ts, times[0]):
                raise ValueError("Unmatched times")
            times.append(ts)
            arrays.append(arr)
        baseline = times[0] < 50
        if baseline.sum() < 10:
            raise ValueError("Opening missing samples")
        ref = np.median(arrays[0][baseline], axis=0)
        for job, arr in zip(jobs, arrays, strict=True):
            yield dict(job=job, key=meta["key"], **compare(arr, ref))


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("trial", nargs="+", type=Path)
    a = p.parse_args()
    jobs = [a.reference, *a.trial]
    if len(jobs) != len(set(jobs)):
        raise ValueError("Duplicate arm")
    data = list(run(ROOT.parent, jobs))
    if len(data) != 20 * len(jobs):
        raise ValueError("Expected all 20 cases")
    write(ROOT / "appearance.csv", data)
    (ROOT / "complete.json").write_text(json.dumps({"rows": len(data)}))


if __name__ == "__main__":
    main()
