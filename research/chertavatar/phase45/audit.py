"""Cross-process comparison. Do not infer identity from a matching render time."""

import argparse
import csv
import json

import numpy as np

from .pair import read


def compare(one, two, ma, mb):
    a, _, x = read(one)
    b, _, y = read(two)
    for field in ["pcm", "steps", "seed", "blocks"]:
        if a[field] != b[field]:
            raise ValueError("Different " + field)
    for k in ["bare", "look"]:
        default = {"bare": False, "look": 7}[k]
        if a.get(k, default) != b.get(k, default):
            raise ValueError("Different " + k)
    conditions = [json.loads((p / "conditions.json").read_text()) for p in [one, two]]
    for f in ["base_sha", "adapter_sha", "worker_sha", "upstream_module_sha"]:
        if conditions[0][f] != conditions[1][f]:
            raise ValueError("Revision mismatch")
    keys = set(a["portraits"].split(","))
    if keys != set(b["portraits"].split(",")):
        raise ValueError("Missing people")
    for key in sorted(keys):
        for i in range(a["blocks"]):
            s = x[key, ma, i]
            t = y[key, mb, i]
            yield {
                "a": one.name,
                "b": two.name,
                "key": key,
                "i": i,
                "ma": ma,
                "mb": mb,
                "first": s["ms"],
                "second": t["ms"],
                "rgb": int(s["sha"] == t["sha"]),
                "latent": int(s["state"][6:8] == t["state"][6:8]),
                "state": int(s["state"] == t["state"]),
            }


def main():
    from inputs import ROOT

    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="+", help="id:source:id:source")
    a = ap.parse_args()
    table = []
    for item in a.pairs:
        x, ma, y, mb = item.split(":")
        rows = list(compare(ROOT.parent / x, ROOT.parent / y, ma, mb))
        print(
            item,
            len(rows),
            sum(r["rgb"] for r in rows),
            sum(r["state"] for r in rows),
            np.percentile(
                [[r["first"], r["second"]] for r in rows], [50, 95], axis=0
            ).round(2),
        )
        table += rows
    with (ROOT / "audit.csv").open("x", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    (ROOT / "complete.json").write_text(json.dumps({"rows": len(table)}))


if __name__ == "__main__":
    main()
