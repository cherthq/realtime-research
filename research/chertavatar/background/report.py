"""Recompute the paired study results from the checked-in measurements."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name("paired.csv")
PEOPLE = {f"call{i:02}" for i in (1, 3, 4, 5, 6, 8, 9, 10)}


def groups(path=DATA):
    panels = defaultdict(dict)
    with path.open() as f:
        for row in csv.DictReader(f):
            key = int(row["width"]), int(row["packet"]), row["audio"]
            person = row["portrait"]
            if person in panels[key] or int(row["frames"]) != 1529:
                raise ValueError(f"Duplicate or incomplete comparison for {person}")
            width = key[0]
            tiles = (width // 32) * (width * 3 // 4 // 32)
            if not 0 < int(row["protected"]) < tiles:
                raise ValueError("Bad portrait mask size")
            panels[key][person] = row
    if any(set(rows) != PEOPLE for rows in panels.values()):
        raise ValueError("Expected a matched set of eight portraits per panel")
    return panels


def paired(rows, metric):
    values = np.array(
        [
            [float(row[f"{arm}_{metric}"]) for arm in ("baseline", "mix")]
            for _, row in sorted(rows.items())
        ]
    )
    if not np.isfinite(values).all():
        raise ValueError("Missing measurement")
    diff = values[:, 1] - values[:, 0]
    rng = np.random.default_rng(5265)
    samples = rng.choice(diff, size=(4000, len(diff))).mean(axis=1)
    return values, np.percentile(samples, [2.5, 97.5])


if __name__ == "__main__":
    for key, rows in groups().items():
        print(*key)
        for metric in (
            "rms",
            "brightness",
            "p99_step",
            "ambiguous",
            "median_ms",
            "p95_ms",
        ):
            values, (lo, hi) = paired(rows, metric)
            a, b = values.mean(axis=0)
            print(
                f"  {metric:13} {a:.3f} → {b:.3f}   paired change {b - a:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            )
            if metric == "rms":
                lower = int((values[:, 1] < values[:, 0]).sum())
                print(
                    f"  Reduction {100 * (1 - b / a):.1f}%   lower on {lower}/{len(rows)} portraits"
                )
        for metric in ("blinks", "misses", "encoded_misses"):
            values, _ = paired(rows, metric)
            a, b = values.sum(axis=0)
            print(f"  total {metric} {a:.0f} → {b:.0f}")
