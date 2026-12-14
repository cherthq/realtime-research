"""Check full-frame exposure, contrast and step size on the stable branch."""

import csv
import json
import sys
from pathlib import Path

import numpy as np


def report(root):
    vis = root / "a14prospect-vis"
    data = [
        json.loads(line)
        for line in (vis / "screen.jsonl").read_text().splitlines(keepends=True)
        if line.endswith("\n")
    ]
    output = []
    for who, _, _, start, resume in json.loads(
        (root / "a14prospect" / "protocol.json").read_text()
    )["runs"]:
        rows = [r for r in data if r["who"] == who and r["silence"]]
        assert len(rows) == round((resume - start) * 32 * 24 / 25)
        baseline = np.median([r["raw"] for r in rows if r["k"] < 32])
        dt = np.diff([r["k"] for r in rows])
        assert np.isin(dt, [1, 2]).all()
        for field, contrast in [("raw", "contrast"), ("adjusted", "adj_contrast")]:
            val = np.array([r[field] for r in rows])
            delta = np.abs(val - baseline)
            span = np.array([r[contrast] for r in rows])
            output.append(
                {
                    "portrait": who,
                    "mode": field,
                    "peak_change": round(delta.max(), 2),
                    "p95_change": round(np.percentile(delta, 95), 2),
                    "peak_step": round(np.max(np.abs(np.diff(val)) / dt), 2),
                    "median_contrast": round(np.median(span), 2),
                    "min_contrast": round(span.min(), 2),
                }
            )
    with (vis / "screen.csv").open("w", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
