"""Disaggregate an existing matched motion study by boundary type."""

import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from .design import DEVELOPMENT, TRANSFER

ARMS = ("adaptive4", "adaptive2", "fixed", "hold28")


def seam(a, b):
    if a // 32 != b // 32:
        return "block"
    if a // 16 != b // 16:
        return "mid"
    return "inside"


def summarize(rows):
    groups = defaultdict(dict)
    for r in rows:
        if r["method"] not in ARMS or r["key"] not in DEVELOPMENT + TRANSFER:
            raise ValueError("Foreign arm")
        for a, b, k, s, v in r["samples"]:
            record = groups[r["key"], a, b, k]
            if r["method"] in record:
                raise ValueError("Duplicate interval")
            if k not in (1, 8) or b - a not in (k, k + 1):
                raise ValueError("Endpoint mismatch")
            record[r["method"]] = v if s >= 6 else None
    buckets = defaultdict(list)
    for (who, a, b, k), r in groups.items():
        if set(r) != set(ARMS):
            raise ValueError("Missing comparison")
        values = [r[m] for m in ARMS]
        if None not in values:
            buckets[who, k, seam(a, b)].append(values)
    for who in DEVELOPMENT + TRANSFER:
        for k in (1, 8):
            for typ in ("inside", "mid", "block"):
                a = np.array(buckets[who, k, typ])
                if len(a) < 18 or not np.isfinite(a).all():
                    raise ValueError("Insufficient matched endpoints")
                for m, col in zip(ARMS, a.T, strict=True):
                    yield {
                        "who": who,
                        "lag": k,
                        "region": typ,
                        "method": m,
                        "n": len(a),
                        "med": np.median(col),
                        "p95": np.quantile(col, 0.95),
                    }


def main():
    from inputs import ROOT

    src = Path(os.environ["CHERT_PREV"]) / "shoulderpath"
    assert (src / "complete.json").exists()
    with (src / "movement.jsonl").open() as stream:
        rows = list(summarize(json.loads(x) for x in stream))
    with (ROOT / "seams.csv").open("x", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    (ROOT / "complete.json").write_text(json.dumps({"rows": len(rows)}))
    for k in (1, 8):
        for typ in ("inside", "mid", "block"):
            key = {
                (r["who"], r["method"]): r["med"]
                for r in rows
                if r["region"] == typ and r["lag"] == k
            }
            a = np.array([[key[w, m] for m in ARMS] for w in TRANSFER])
            print(
                k,
                typ,
                "medians",
                np.median(a, axis=0).round(4),
                "split/whole2",
                round(float(np.median(a[:, 2] / a[:, 1])), 3),
                "below",
                int(sum(a[:, 2] < a[:, 1])),
            )


if __name__ == "__main__":
    main()
