"""Matched grid: regular 512, short 512 and short 640 projected to 512."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import seed_report, size_check
from .follow_size import verify
from .replicate import SEEDS
from .size_repeat import LABEL

EXTRA = (
    "block_speed",
    "half_speed",
    "rest_speed",
    "quarter_speed",
    "travel32",
    "travel64",
)
COMP = (
    ("regular512", "short512"),
    ("short512", "short640"),
    ("regular512", "short640"),
)


def records(folder, arm, seed, code):
    metrics = pd.DataFrame(seed_report.metrics(folder, arm, seed))
    motion = pd.read_csv(folder / "movement.csv").rename(
        columns={"key": "portrait", "clock": "track"}
    )
    more = metrics.merge(
        motion[["portrait", "track", *EXTRA]],
        on=["portrait", "track"],
        how="left",
        validate="1:1",
    )
    more.loc[more.coverage < 0.95, list(EXTRA)] = np.nan
    return more.assign(arm=code)


def sample(archive, root, index):
    seed = SEEDS[index - 1]
    raw = archive / f"rnd{index}s"
    short = root / f"narrow{index}"
    score = root / f"readnarrow{index}"
    wide = archive / f"readseed{index}"
    matched = verify(raw, short, index)
    complete = json.loads((short / "complete.json").read_text())
    reader = json.loads((score / "complete.json").read_text())
    if (
        reader
        != {
            "source": short.name,
            "index": index,
            "states": 192,
            "identical_framesets": matched,
        }
        or complete["samples"] != 192
    ):
        raise ValueError("Missing verification")
    _, old, _ = size_check.obtain(archive, index)
    check = pd.read_csv(score / "apertures.csv").assign(seed=seed)
    base = old.query("arm=='split4'")
    pd.testing.assert_frame_equal(
        base.reset_index(drop=True),
        check.query("arm=='split4'").reset_index(drop=True),
        check_dtype=False,
        rtol=1e-7,
        atol=1e-10,
    )
    extra = pd.concat(
        [
            base.assign(arm="regular512"),
            check[check.arm == LABEL].assign(arm="short512"),
            old[old.arm == LABEL].assign(arm="short640"),
        ],
        ignore_index=True,
    )
    if (
        len(extra) != 48
        or not set(extra.mirror) == {0, 1}
        or extra.duplicated(["portrait", "mirror", "arm"]).any()
    ):
        raise ValueError("Missing mouth panel")
    panel = pd.concat(
        [
            records(raw, "split4", seed, "regular512"),
            records(score, LABEL, seed, "short512"),
            records(wide, LABEL, seed, "short640"),
        ],
        ignore_index=True,
    )
    return (
        panel,
        extra,
        {
            "seed": seed,
            "states": 192,
            "identical_rgb_blocks": matched,
            "min_coverage": panel.coverage.min(),
            "mouth_complete": int(extra["count"].eq(768).sum()),
        },
    )


def paired(d, cols, ratio, track):
    for name in cols:
        table = d.pivot(index=["portrait", "seed"], columns="arm", values=name)
        for a, b in COMP:
            x = table[[a, b]].set_axis(["base", "test"], axis=1)
            scores = seed_report.summarize(x, ratio)
            point = 1 if ratio else 0
            draws = [scores["seed" + str(i)] for i in range(1, 5)]
            stable = scores["pairs"] == 32 and (
                (min(draws) > point and scores["low"] > point)
                or (max(draws) < point and scores["high"] < point)
            )
            yield dict(
                control=a, test=b, track=track, metric=name, consistent=stable, **scores
            )


def estimate(panel, extra):
    for track in ("display", "raw", "face", "mirror"):
        body = track in ("display", "raw")
        cols = (*seed_report.BODY, *EXTRA) if body else seed_report.FACE
        yield from paired(panel[panel.track == track], cols, body, track)
    for m in [0, 1]:
        q = extra[extra.mirror == m].copy()
        q.loc[q["count"] != 768, list(size_check.STRICT)] = np.nan
        yield from paired(q, size_check.STRICT, False, "quiet" + str(m))


def main():
    p = argparse.ArgumentParser()
    for name in ["archive", "root", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--until", type=int, choices=range(1, 5), default=4)
    args = p.parse_args()
    items = [sample(args.archive, args.root, k) for k in range(1, args.until + 1)]
    observations, gaps, proof = zip(*items, strict=True)
    print(pd.DataFrame(proof).to_string(index=False))
    if args.until != 4:
        return
    panel = pd.concat(observations, ignore_index=True)
    extra = pd.concat(gaps, ignore_index=True)
    results = pd.DataFrame(estimate(panel, extra))
    old = pd.read_csv(args.out.parent / "size_effects.csv")
    contrast = results.query("control=='regular512' and test=='short640'")
    joint = old.merge(contrast, on=["track", "metric"], validate="1:1")
    if len(joint) != len(old):
        raise ValueError("Missing prior contrasts")
    for key in ("estimate", "low", "high"):
        if not np.allclose(
            joint[key + "_x"], joint[key + "_y"], rtol=2e-5, atol=1e-6, equal_nan=True
        ):
            raise ValueError(("Prior comparison drift", key))
    for name, data in [
        ("size_manifest", pd.DataFrame(proof)),
        ("scales", results),
        ("size_tracks", panel),
        ("size_aperture", extra),
    ]:
        data.to_csv(
            args.out / (name + ".csv"),
            index=False,
            float_format="%.9g",
            lineterminator="\n",
        )
    print(
        results.query("track=='display'")[
            ["control", "test", "metric", "estimate", "low", "high"]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
