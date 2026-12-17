"""Match warm service at fixed steps and test state and image equality."""

import csv
import json
from statistics import median

import numpy as np


def read(path):
    if not (path / "complete.json").is_file():
        raise ValueError("incomplete run")
    config = json.loads((path / "protocol.json").read_text())
    info = json.loads((path / "complete.json").read_text())
    rows = [json.loads(x) for x in (path / "blocks.jsonl").read_text().splitlines()]
    index = {(r["portrait"], r["method"], r["i"]): r for r in rows}
    intended = {
        (key, m, i)
        for key in config["portraits"].split(",")
        for m in config["modes"].split(",")
        for i in range(config["blocks"])
    }
    if (
        len(rows) != len(index)
        or set(index) != intended
        or info["samples"] != len(rows)
    ):
        raise ValueError("pairing error")
    return config, info, index


def compare(source):
    config, _, index = read(source)
    modes = config["modes"].split(",")
    for first, second in [("native", "whole"), ("split", "fast")]:
        if not {first, second}.issubset(modes):
            continue
        for key in config["portraits"].split(","):
            for i in range(config["blocks"]):
                a, b = [index[key, m, i] for m in (first, second)]
                if not min(a["ms"], b["ms"]) > 0 or not np.isfinite(a["ms"] + b["ms"]):
                    raise ValueError("invalid service")
                row = {
                    "job": source.name,
                    "key": key,
                    "i": i,
                    "steps": config["steps"],
                    "seed": config["seed"],
                    "control": first,
                    "trial": second,
                    "rgb": int(a["sha"] == b["sha"]),
                    "latent": int(a["state"][6:8] == b["state"][6:8]),
                    "state": int(a["state"] == b["state"]),
                    "cue": int(a["state"][-1] == b["state"][-1]),
                }
                for tag, r in [("a", a), ("b", b)]:
                    for stat in ("ms", "front", "back", "prefix_bytes"):
                        row[f"{tag}_{stat}"] = round(r[stat], 4)
                    for k, v in r.get("stages", {}).items():
                        row[f"{tag}_{k}"] = round(
                            v + r.get("front_stages", {}).get(k, 0), 4
                        )
                yield row


def summary(rows):
    def vals(tag):
        return np.array([r[tag] for r in rows], float)

    x, y = vals("a_ms"), vals("b_ms")
    split = rows[0]["control"] == "split"
    print(
        rows[0]["job"],
        len(rows),
        "ms",
        np.round(np.percentile(x, [50, 95]), 2),
        np.round(np.percentile(y, [50, 95]), 2),
        "ratio",
        round(median(x) / median(y), 4),
        "wins",
        int(sum(y < x)),
        "rgb",
        int(sum(vals("rgb"))),
        "state",
        int(sum(vals("state"))),
        "front/back p95",
        [round(float(np.percentile(vals(k), 95)), 2) for k in ["b_front", "b_back"]],
        "late",
        sum(int(v > 640) for col in ["b_front", "b_back"] for v in vals(col))
        if split
        else int(sum(y > 1280)),
    )


def main():
    import sys

    from inputs import ROOT

    table = []
    for job in sys.argv[1:]:
        rows = list(compare(ROOT.parent / job))
        summary(rows)
        table += rows
    with (ROOT / "timing.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted(set().union(*(set(r) for r in table))))
        w.writeheader()
        w.writerows(table)
    (ROOT / "complete.json").write_text(json.dumps({"rows": len(table)}))


if __name__ == "__main__":
    main()
