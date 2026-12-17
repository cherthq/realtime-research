"""Offline detector sensitivity. Synthetic luma changes never feed the renderer."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from replay.auto_watch import Watch


def transform(values, case):
    t = np.arange(values.size).reshape(values.shape) / 25.0
    if case == "raw":
        return values
    ramp = {
        "gradual_08": (0.08, 16),
        "gradual_15": (0.15, 16),
        "step_06": (0.06, 0.32),
        "fade_90": (0.9, 8),
    }
    loss, duration = ramp[case]
    # Changes start 8 ticks into a block, not on a block boundary.
    return values * (1 - loss * np.clip((t - 13.12) / duration, 0, 1))


def alert(values, silent, arm):
    watch = Watch()
    for i, (val, ok) in enumerate(zip(values, silent, strict=True)):
        watch, _, hit = watch.step(val, ok, i, i - 1, arm)
        if hit:
            return i
    return None


def report(root):
    folder = root / "a14prospect"
    data = [
        json.loads(line)
        for line in (folder / "blocks.jsonl").read_text().splitlines(keepends=True)
        if line.endswith("\n")
    ]
    results = []
    for who in ("call03", "call04"):
        clean = [
            r
            for r in data
            if r["who"] == who and r["arm"] == "control" and 10 <= r["i"] < 90
        ]
        assert len(clean) == 80
        for case in ("raw", "gradual_08", "gradual_15", "step_06", "fade_90"):
            y = transform(np.array([r["luma"] for r in clean]), case)
            for arm in ("early", "stable"):
                hit = alert(y, [r["quiet"] for r in clean], arm)
                severe = np.flatnonzero(y.flatten() < np.median(y[0]) * 0.5)
                results.append(
                    {
                        "portrait": who,
                        "case": case,
                        "arm": arm,
                        "first_possible_change_s": round((hit + 1) * 1.28, 2)
                        if hit is not None
                        else None,
                        "first_below_half_s": round(severe[0] / 25, 2)
                        if len(severe)
                        else None,
                    }
                )
    with (folder / "sensitivity.csv").open("w", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
