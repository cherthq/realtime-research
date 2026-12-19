"""Recheck movement and mouth aperture under four additional seed assignments."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import seed_report, tables
from .checks import require
from .size_repeat import SEEDS, TRANSFER, LABEL, settings

TRACKS = {
    "display": ("net8", "net32", "net64"),
    "raw": ("net8", "net32", "net64"),
    "face": ("low_lid", "half_lid", "open_ms", "quiet_swing_ms", "speech_move"),
    "mirror": ("low_lid", "half_lid", "open_ms", "quiet_swing_ms", "speech_move"),
}
STRICT = ("pause_ms8", "pause_mean4", "pause_p95_4", "voice_mean4")


def json_file(src, key):
    return json.loads((src / (key + ".json")).read_text())


def obtain(root, i):
    seed = SEEDS[i - 1]
    src = root / f"bigseed{i}"
    scores = root / f"readseed{i}"
    label, _ = seed_report.check(root / f"rnd{i}s", i, "s", seed)
    cfg = json_file(src, "protocol")
    settings(cfg, i)
    records = tables.lines(src / "blocks.jsonl")
    resized = tables.lines(scores / "scaled.jsonl")
    opening = tables.lines(src / "guards.jsonl")
    idx = [(p, j) for p in TRANSFER for j in range(24)]
    require(
        json_file(src, "complete")["samples"] == 192
        and json_file(scores, "complete") == dict(source=src.name, index=i, blocks=192)
        and [(r["portrait"], r["seed"]) for r in opening]
        == [(p, seed + int(p[-2:]) - 1) for p in TRANSFER]
        and [(r["portrait"], r["i"]) for r in resized] == idx
        and [(r["portrait"], r["i"]) for r in records] == idx
        and all(
            x["from_rgb"] == y["sha"]
            and x["method"] == y["method"] == "fast"
            and len(x["sha"]) == 64
            and x["sha"] != x["from_rgb"]
            for x, y in zip(resized, records, strict=True)
        ),
        "Unmatched 640-to-512 projections",
    )
    rows = pd.DataFrame(seed_report.metrics(scores, LABEL, seed))
    extra = pd.read_csv(scores / "apertures.csv")
    require(
        set(extra.arm) == {LABEL, label} and len(extra) == 32,
        "Missing aperture measures",
    )
    return (
        rows,
        extra.assign(seed=seed),
        dict(
            seed=seed,
            blocks=len(records),
            matched=len(resized),
            portraits=len(opening),
            tracked=int(extra["count"].eq(768).sum()),
        ),
    )


def effect(track, name, matrix, ratio):
    m = matrix[["split4", LABEL]].set_axis(["base", "test"], axis=1)
    score = seed_report.summarize(m, ratio)
    pivot = int(ratio)
    medians = [score["seed" + str(i)] for i in range(1, 5)]
    allpairs = score["pairs"] == 32
    same_sign = allpairs and (
        (score["low"] > pivot and min(medians) > pivot)
        or (score["high"] < pivot and max(medians) < pivot)
    )
    return dict(track=track, metric=name, **score, consistent=bool(same_sign))


def effects(control, trial, extra):
    rows = pd.concat([control[control.arm == "split4"], trial], ignore_index=True)
    samples = 8 * 4 * 2
    require(
        trial.arm.eq(LABEL).all()
        and len(rows) == 4 * samples
        and set(rows.track) == set(TRACKS)
        and not rows.duplicated(["arm", "track", "portrait", "seed"]).any()
        and rows.coverage.between(0, 1).all(),
        "Missing paired tracks",
    )
    for track, features in TRACKS.items():
        current = rows[rows.track == track]
        for k in features:
            values = current.pivot(index=["portrait", "seed"], columns="arm", values=k)
            yield effect(track, k, values, track in ("display", "raw"))
    require(
        len(extra) == 2 * samples
        and set(extra.arm) == {"split4", LABEL}
        and extra["count"].between(0, 768).all()
        and set(extra.mirror) == {0, 1}
        and not extra.duplicated(["arm", "portrait", "mirror", "seed"]).any(),
        "Invalid silent support",
    )
    full = extra[extra["count"] == 768]
    require(
        full.pause_ticks.eq(61).all()
        and full.pause_pairs4.eq(53).all()
        and np.isfinite(full[list(STRICT)]).all().all()
        and full.pause_ms8.between(0, 61 * 40).all(),
        "Mismatched pause clock",
    )
    for v in (0, 1):
        current = extra[extra.mirror == v]
        g = current[list(STRICT)].where(current["count"].eq(768))
        for k in STRICT:
            matrix = current.assign(value=g[k]).pivot(
                index=["portrait", "seed"], columns="arm", values="value"
            )
            yield effect("quiet" + str(v), k, matrix, False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    items = [obtain(a.root, i) for i in range(1, 2 if a.pilot else 5)]
    runs, gaps, proof = zip(*items, strict=True)
    meta = pd.DataFrame(proof)
    print(meta.to_string(index=False))
    if a.pilot:
        return
    panel = pd.concat(runs, ignore_index=True)
    context = pd.concat(gaps, ignore_index=True)
    control = pd.read_csv(a.out / "seed_panel.csv")
    result = pd.DataFrame(effects(control, panel, context))
    # Keep full precision to recompute shallow slopes and ties on the new arm.
    for name, table in [("manifest", meta), ("panel", panel), ("opening", context)]:
        table.to_csv(a.out / f"size_{name}.csv", index=False, lineterminator="\n")
    tables.save(a.out / "size_effects.csv", result)
    print(
        result[result.track.isin(["display", "face", "quiet0"])]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
