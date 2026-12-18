"""Whole vs split and student control across the registered 30-minute transfers."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import intervals, long_face, longitudinal, stability, tables, validation
from .horizon import count
from .posture import LAGS

MATCH = (("w", "c"), ("c", "d"), ("w", "d"))
ARMS = {"c": ("fast", 4), "d": ("fast", 2), "w": ("whole", 4)}
PANEL = tuple(v for v in validation.COHORT if v[2] != "dev")


def layout(arm, key):
    suffix = key[-2:]
    if arm == "c":
        return "longc" + suffix, "movev" + suffix, "mirror10"
    return "long" + arm + suffix, "move" + arm + suffix, "mirrored" + arm + suffix


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def stream(root, arm, key, seed):
    job, _, mirror = layout(arm, key)
    config = json.loads((root / job / "protocol.json").read_text())
    meta = json.loads((root / job / "complete.json").read_text())
    n = count(1800)
    require(
        (config["mode"], config["steps"]) == ARMS[arm]
        and config["portrait"] == key
        and config["seed"] == seed
        and config["guard"] == "plain"
        and not config["style"]
        and not config["lowmem"]
        and config["record_rng"]
        and config["seconds"] == 1800
        and meta["selected"] == len(long_face.TICK)
        and meta["samples"] == n
        and meta["ticks"] == 32 * n
        and len(meta["recorded"]) == len(config["pcm"]) == 64,
        "Wrong arm, seed or length",
    )
    blocks = tables.lines(root / job / "blocks.jsonl")
    require(
        len(blocks) == n
        and all(
            r["portrait"] == key
            and r["i"] == i
            and r["phase"] == i % 25
            and r["clock"] == 1920 * (89 + 32 * (i + 1))
            and r["method"] == config["mode"]
            and len(r["light"]) == len(r["move"]) == 32
            for i, r in enumerate(blocks)
        ),
        "Departure from the audio clock",
    )
    require(
        json.loads((root / mirror / "complete.json").read_text())[job]
        == meta["selected"],
        "Missing reflected samples",
    )
    return config["pcm"], meta["recorded"]


def record(root, arm, key, seed, group, exposure):
    job, _, _ = layout(arm, key)
    t = stability.blocks(root, job)
    x = validation.light(root, job)
    shown = validation.playback(x)
    keep = (np.arange(x.size) + 89) % 25 != 24
    require(
        np.array_equal(
            shown, np.repeat(x[keep], 1 + np.r_[~keep[1:], False][keep].astype(int))
        ),
        "Playback mask mismatch",
    )
    cycles = pd.DataFrame(
        stability.series(
            job, intervals.read(root / ("drift" + job[4:]) / (job + ".csv"))
        )
    )
    for name in ["photo", "warm", "detail", "luma"]:
        early = cycles.loc[cycles.cycle < 4, name].median()
        late = cycles.loc[cycles.cycle >= 52, name].median()
        t[name + "_first"] = early
        t[name + "_last"] = late
        t[name + "_delta"] = late - early
    return {
        "key": key,
        "seed": seed,
        "group": group,
        "arm": arm,
        **t,
        **{"common_" + k: v for k, v in validation.counts(x, exposure).items()},
        "display_own_dark": validation.counts(x, np.median(x[:800]))[
            "display_dark_ticks"
        ],
        "display_own_black": validation.counts(x, np.median(x[:800]))[
            "display_black_ticks"
        ],
    }


def matched_face(root, key, a, b):
    (left, _, xflip), (right, _, yflip) = [layout(j, key) for j in (a, b)]
    x, y = (validation.light(root, j) for j in (left, right))
    visible = np.minimum(x, y)[long_face.TICK] >= np.median(x[:800]) * 0.5
    for flip in (0, 1):
        ref = long_face.measured(root, left, key, flip, xflip)
        target = long_face.measured(root, right, key, flip, yflip)
        for row in long_face.index(ref, target, visible):
            r = a if row.pop("arm") == "original" else b
            yield dict(key=key, comparison=b + "_vs_" + a, arm=r, flip=flip, **row)


def panel(root, cohort=PANEL):
    levels, face = [], []
    sound = set()
    for key, seed, group in cohort:
        streams = {stream(root, arm, key, seed) for arm in ARMS}
        require(len(streams) == 1, "Different PCM or generator stream")
        sound.add(streams.pop()[0])
        exposure = np.median(validation.light(root, layout("c", key)[0])[:800])
        for arm in ARMS:
            levels.append(record(root, arm, key, seed, group, exposure))
        for a, b in MATCH:
            face.extend(matched_face(root, key, a, b))
    require(len(sound) == 1, "Mixed audio schedules")
    readers = [layout(j, k)[1] for k, _, _ in cohort for j in ARMS]
    paths = longitudinal.arms(root, readers)
    against = [
        (layout(a, key)[0], layout(b, key)[0]) for key, _, _ in cohort for a, b in MATCH
    ]
    data = pd.DataFrame(validation.clean_motion(paths, root, against))
    motion = pd.DataFrame(longitudinal.pair_motion(paths, against))
    return dict(
        long_arms=pd.DataFrame(levels),
        long_aperture=pd.DataFrame(face),
        long_displacement=data,
        long_windows=motion,
    )


def estimates(table):
    require(
        len(table) == len(PANEL) * len(LAGS) * len(MATCH), "Incomplete motion panel"
    )
    out = []
    for a, b in MATCH:
        for lag in LAGS:
            r = table[
                (table.base.str[4] == a) & (table.arm.str[4] == b) & (table.lag == lag)
            ]
            require(
                sorted(r.key) == sorted(v[0] for v in PANEL)
                and (r.base == "long" + a + r.key.str[-2:]).all()
                and (r.arm == "long" + b + r.key.str[-2:]).all()
                and r.a.gt(0).all()
                and r.b.gt(0).all()
                and np.allclose(r.ratio, r.b / r.a, rtol=2e-6)
                and (
                    r.paired.gt(0) & r.paired.le(r.bright) & r.bright.le(r.possible)
                ).all(),
                "Broken motion comparison",
            )
            ratio, low, high = np.exp(
                intervals.bootstrap(np.log(r.ratio.to_numpy())[:, None])
            ).ravel()
            out.append(
                dict(
                    comparison=b + "_vs_" + a,
                    lag=lag,
                    n=len(r),
                    ratio=ratio,
                    low=low,
                    high=high,
                    smaller=int(r.b.lt(r.a).sum()),
                    allowed=int(r.ratio.between(0.95, 1.15).sum()),
                    min_coverage=(r.paired / r.bright).min(),
                )
            )
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    data = panel(args.root)
    data["long_ratios"] = estimates(data["long_displacement"])
    for k, v in data.items():
        tables.save(args.out / (k + ".csv"), v)
    print(data["long_ratios"].round(4).to_string(index=False))
    print(
        data["long_arms"]
        .groupby("arm")[["common_dark_ticks", "common_black_ticks", "frozen"]]
        .sum()
    )


if __name__ == "__main__":
    main()
