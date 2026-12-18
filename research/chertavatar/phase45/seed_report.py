"""Do the old displacement and facial estimates survive new initializations?"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import contrast, intervals, tables
from .design import TRANSFER
from .replicate import SEEDS, TREATMENTS

BODY = ("net8", "net32", "net64", "half_err", "block_err", "rest_err", "travel8")
FACE = (
    "low_lid",
    "half_lid",
    "lid_q25",
    "blink",
    "open_ms",
    "sustained_ms",
    "quiet_swing_ms",
    "speech_move",
    "speech_low_ms",
    "av_corr",
)
PAIRS = (
    ("w", "s"),  # splitting only
    ("s", "u"),  # schedule only
    ("u", "a"),  # adapter only
    ("w", "a"),  # combined
    ("s", "a"),
)


def check(source, i, letter, seed):
    cfg = json.loads((source / "protocol.json").read_text())
    info = json.loads((source / "complete.json").read_text())
    guards = tables.lines(source / "guards.jsonl")
    label, mode, count, _ = TREATMENTS[letter]
    if (
        cfg["seed"] != seed
        or cfg["steps"] != count
        or cfg["modes"] != mode
        or cfg["bare"] != (letter == "u")
        or cfg["trim"]
        or cfg["calibrated"]
        or (cfg["width"], cfg["height"]) != (512, 384)
        or cfg["look"] != 7
        or cfg["motion"]
        or cfg["reuse"]
        or cfg["drop"]
        or cfg["stock_cache"]
        or (info["samples"], info["repeat"], info["renderer"]) != (192, i, letter)
        or [(x["portrait"], x["seed"]) for x in guards]
        != [(key, seed + int(key[-2:]) - 1) for key in TRANSFER]
    ):
        raise ValueError("Renderer, portrait order or initialization changed")
    if cfg["pcm"] != "5cb6f68c0cf61a9d78c9405d09e9468c1c59091290bfd20b6595adb6a579e4df":
        raise ValueError("Expected the original four-recording panel")
    return label, mode


def metrics(folder, label, seed):
    face = pd.read_csv(folder / "behavior.csv")
    body = pd.read_csv(folder / "movement.csv")
    for t, col, cats in ((face, "mirror", (0, 1)), (body, "clock", ("raw", "display"))):
        if sorted(zip(t.key, t[col])) != sorted(
            (key, c) for key in TRANSFER for c in cats
        ):
            raise ValueError("Incomplete score tracks")
        if not t.arm.eq(label).all():
            raise ValueError("Scores attached to wrong condition")
    if (
        not face.samples.eq(768).all()
        or not body.n.eq(body.clock.map({"raw": 767, "display": 736})).all()
    ):
        raise ValueError("Incomplete clock")
    for t, names in [(body, BODY), (face, FACE)]:
        for _, row in t.iterrows():
            if t is body:
                coverage = row.valid / (row.n - 2)
                track = row.clock
            else:
                coverage = row.usable / row.samples
                track = "mirror" if row.mirror else "face"
            if not 0 <= coverage <= 1:
                raise ValueError("Invalid coverage")
            values = {
                name: row.get(name, np.nan) if coverage >= 0.95 else np.nan
                for name in names
            }
            yield dict(
                arm=label,
                seed=seed,
                portrait=row.key,
                track=track,
                coverage=coverage,
                **values,
            )


def summarize(x, ratio):
    """One paired effect per seed and portrait. No pooling adjacent frames."""
    if not isinstance(x.index, pd.MultiIndex) or x.index.names != ["portrait", "seed"]:
        raise ValueError("Missing repeated-measures structure")
    if sorted(x.index.tolist()) != sorted((p, s) for p in TRANSFER for s in SEEDS):
        raise ValueError("Unpaired repeat")
    if list(x.columns) != ["base", "test"]:
        raise ValueError("Invalid sample")
    if np.isinf(x.to_numpy()).any() or (ratio and (x <= 0).any().any()):
        raise ValueError("Invalid estimate")
    f = np.exp if ratio else np.asarray
    y = np.log(x) if ratio else x
    z = (y.test - y.base).unstack("seed").loc[list(TRANSFER), list(SEEDS)]
    reported = {"pairs": int(z.count().sum()), "larger": int((z > 0).sum().sum())}
    # Every repeat is required for a portrait to enter the pooled estimate.
    valid = z.dropna()
    reported["portraits"] = len(valid)
    reported["scale"] = "ratio" if ratio else "change"
    for i, seed in enumerate(SEEDS, 1):
        reported[f"seed{i}"] = float(f(z[seed].dropna().median()))
    if len(valid) >= 5:
        effects = np.median(valid.to_numpy(), axis=1)
        point, lo, hi = (float(f(r[0])) for r in intervals.bootstrap(effects[:, None]))
        reported.update(estimate=point, low=lo, high=hi)
    return reported


def compare(scores):
    for track, g in scores.groupby("track"):
        movement = track in ("display", "raw")
        for metric in BODY if movement else FACE:
            values = g.pivot(index=["portrait", "seed"], columns="arm", values=metric)
            for i, j in PAIRS:
                lhs, rhs = TREATMENTS[i][0], TREATMENTS[j][0]
                x = values[[lhs, rhs]].set_axis(["base", "test"], axis=1)
                yield dict(
                    base=lhs,
                    test=rhs,
                    track=track,
                    metric=metric,
                    **summarize(x, movement),
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--prefix", default="rnd")
    a = p.parse_args()
    meta, rows = [], []
    for i, seed in enumerate(SEEDS, 1):
        specs = {}
        for letter in TREATMENTS:
            name = f"{a.prefix}{i}{letter}"
            label, mode = check(a.root / name, i, letter, seed)
            specs[label] = name + ":" + mode
            rows.extend(metrics(a.root / name, label, seed))
        meta.extend(dict(seed=seed, **s) for s in contrast.states(a.root, specs))
    scores = pd.DataFrame(rows)
    table = pd.DataFrame(compare(scores))
    tables.save(a.out / "seed_setup.csv", meta)
    tables.save(a.out / "seed_panel.csv", scores)
    tables.save(a.out / "seed_effects.csv", table)
    print(
        table[
            (table.track == "display") & table.metric.str.startswith("net")
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
