"""Reduce two paired, instrumented passes without exposing activation tensors."""

import argparse
import csv
import json

import numpy as np


def groups(lines, n):
    by = {}
    proof = {}
    for record in lines:
        features = record["features"]
        i = record["index"]
        if (i, features) in proof:
            raise ValueError("Duplicate observation")
        proof[i, features] = record["sha"]
        block = set()
        for row in record["rows"]:
            key = row["part"], row["layer"], row["step"]
            if key in block:
                raise ValueError("Duplicate layer")
            block.add(key)
            by.setdefault(key, []).append(row)
    if set(proof) != {(i, b) for i in range(n) for b in (False, True)}:
        raise ValueError("Missing sample")
    if not all(proof[i, True] == proof[i, False] for i in range(n)):
        raise ValueError("Not the same image")
    for (part, layer, step), rows in sorted(by.items()):
        if len(rows) != n:
            raise ValueError("Missing activation")
        d = {"part": part, "layer": layer, "step": step, "n": n}
        for col in ["ms", "cos", "change", "rel", "align", "tokens"]:
            values = [r[col] for r in rows if r.get(col) is not None]
            if not values:
                continue
            if len(values) != n or not np.isfinite(values).all():
                raise ValueError("Incomplete")
            d[col] = float(np.median(values))
        yield d


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("source")
    a = p.parse_args()
    src = ROOT.parent / a.source
    info = json.loads((src / "complete.json").read_text())
    data = list(
        groups(
            (json.loads(z) for z in (src / "layers.jsonl").read_text().splitlines()),
            info["blocks"],
        )
    )
    with (ROOT / "profile.csv").open("x", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=sorted(set().union(*(set(r) for r in data))))
        w.writeheader()
        w.writerows(data)
    roll = {
        k: [
            round(sum(r["ms"] for r in data if r["part"] == k and r["step"] == s), 2)
            for s in range(4)
        ]
        for k in {r["part"] for r in data if "ms" in r}
    }
    print(roll)
    (ROOT / "complete.json").write_text(
        json.dumps({"rows": len(data), "timings": roll})
    )


if __name__ == "__main__":
    main()
