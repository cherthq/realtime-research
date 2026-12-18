"""Paired case-level verification for the public panel motion supplement."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .external import panel
from .external_report import audit
from .intervals import bootstrap, rnd
from .posture import LAGS, visible


def traces(folder, job, items):
    d = folder / ("body" + job)
    if json.loads((d / "complete.json").read_text()) != dict(
        job=job, cases=len(items), measure="body"
    ):
        raise ValueError("Missing posture observations")
    a = pd.read_csv(d / "light.csv", dtype={"key": str})
    b = pd.read_csv(d / "motion.csv", dtype={"key": str})
    if (
        a.empty
        or not (a.light.between(0, 255)).all()
        or not (b.run == job).all()
        or not np.array_equal(b.points >= 6, b.px.notna())
        or (b.px < 0).any()
        or np.isinf(b.px.to_numpy()).any()
    ):
        raise ValueError("Invalid auxiliary observations")
    light = {}
    pairs = {}
    for item in items:
        key = item["key"]
        n = item["frames"]
        x = a[a.key == key].set_index("t").light
        if list(x.index) != [i for i in range(0, n, 4) if visible(i)]:
            raise ValueError("Missing light measurements")
        light[key] = x
        for k in LAGS:
            y = b[(b.key == key) & (b.lag == k)].set_index("t")[["px", "power"]]
            expected = [i for i in range(0, n - k, 8) if visible(i) and visible(i + k)]
            if list(y.index) != expected or not y.power.between(0, k).all():
                raise ValueError("Unmatched movement clocks")
            pairs[key, k] = y
    if sum(map(len, light.values())) != len(a) or sum(map(len, pairs.values())) != len(
        b
    ):
        raise ValueError("Unexpected observations")
    return light, pairs


def result(x, y, a, b, anchor, k):
    if (
        anchor <= 0
        or not x.index.equals(y.index)
        or not a.power.equals(b.power)
        or not a.index.isin(x.index).all()
        or not (a.index + k).isin(x.index).all()
    ):
        raise ValueError("Different audio or grid")
    at = x.index.get_indexer(a.index)
    end = x.index.get_indexer(a.index + k)
    dark = (np.minimum(x, y).to_numpy() < 0.5 * anchor).astype(int)
    prefix = np.r_[0, dark.cumsum()]
    bright = prefix[end + 1] == prefix[at]
    tracks = a.px.notna() & b.px.notna()
    use = tracks & bright
    eligible = use.sum() >= max(20, 0.8 * len(use))
    aa, bb = (float(z.px[use].median()) if eligible else None for z in (a, b))
    return dict(
        scheduled=len(use),
        lit=int(bright.sum()),
        tracks=int(tracks.sum()),
        used=int(use.sum()),
        px_a=rnd(aa),
        px_b=rnd(bb),
        ratio=rnd(bb / aa if aa else None),
    )


def check(root, jobs):
    frames = audit(root, jobs)
    if set(frames) != {"whole", "split", "few", "guard"}:
        raise ValueError("Run all four public methods")
    recordings = {}
    for job in jobs:
        spec = json.loads((root / job / "protocol.json").read_text())
        recordings[spec["method"]] = traces(root, job, panel(root / spec["source"]))
    exposure, motion, bands = [], [], []
    for key, ref in recordings["split"][0].items():
        anchor = float(ref[ref.index < 300].median())
        for tag, (light, data) in recordings.items():
            y = light[key]
            exposure.append(
                dict(
                    key=key,
                    method=tag,
                    reference=rnd(anchor),
                    samples=len(y),
                    dark=int((y < anchor * 0.5).sum()),
                    near_black=int((y < anchor * 0.1).sum()),
                )
            )
            if tag == "whole":
                continue
            other = "whole" if tag == "split" else "split"
            a, b = recordings[other]
            for k in LAGS:
                point = result(a[key], y, b[key, k], data[key, k], anchor, k)
                motion.append(
                    dict(key=key, control=other, new=tag, lag_ms=k * 40, **point)
                )
    for (a, b, ms), frame in pd.DataFrame(motion).groupby(["control", "new", "lag_ms"]):
        pairs = frame.loc[frame.ratio != "", "ratio"].dropna().to_numpy(float)
        row = dict(
            control=a, new=b, lag_ms=ms, cases=len(pairs), excluded=20 - len(pairs)
        )
        vals = [None] * 3
        if len(pairs) >= 2:
            vals = [seq[0] for seq in bootstrap(pairs[:, None])]
        bands.append(dict(**row, median=rnd(vals[0]), lo=rnd(vals[1]), hi=rnd(vals[2])))
    return pd.DataFrame(exposure), pd.DataFrame(motion), pd.DataFrame(bands)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("jobs", nargs=4)
    a = p.parse_args()
    tables = check(a.root, a.jobs)
    for name, table in zip(("light", "posture", "retention"), tables, strict=True):
        table.to_csv(a.dest / f"external_{name}.csv", index=False, lineterminator="\n")
    print(tables[0].groupby("method")[["samples", "dark", "near_black"]].sum())
    print(tables[-1].to_string(index=False))


if __name__ == "__main__":
    main()
