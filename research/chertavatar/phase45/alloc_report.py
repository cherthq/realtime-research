"""Reconcile an invalid resume with two predeclared allocator controls."""

import argparse
import json
from pathlib import Path

import numpy as np

from .tables import lines, save


def load(root, name):
    source = root / name
    protocol = json.loads((source / "protocol.json").read_text())
    stat = json.loads((source / "complete.json").read_text())
    n = 25 if name.startswith("alloc") else 1407
    data = lines(source / "blocks.jsonl")
    if (
        protocol["steps"] != 4
        or protocol["mode"] != "fast"
        or protocol["style"]
        or protocol["lowmem"]
        or protocol["guard"] != ("weak" if name.startswith("longx") else "plain")
        or protocol["portrait"] != "call01"
        or protocol["seed"] != 127135
        or stat["samples"] != n
        or not stat["recorded"]
        or [x["i"] for x in data] != list(range(n))
    ):
        raise ValueError(name)
    return protocol, stat, data


def consecutive(rows, origin):
    return next(
        (i for i, (r, x) in enumerate(zip(rows, origin)) if r["sha"] != x["sha"]),
        len(rows),
    )


def report(root, include=True):
    a, status, base = load(root, "longc01")
    resumed = load(root, "longx01")[2]
    if not any(v.get("actions") for v in resumed) or any(
        v.get("actions") for v in resumed[:25]
    ):
        raise ValueError("Need an unchanged opening")
    names = ["longc01", "longx01", "allocbase", "allocopen"]
    if include:
        names.append("longx01r")
    for name in names:
        p, sta, data = load(root, name)
        if len(base) == len(data) and (
            p["pcm"] != a["pcm"] or sta["recorded"] != status["recorded"]
        ):
            raise ValueError("Changed waveform or random states")
        first = next((x["i"] for x in data if x.get("actions")), len(data))
        prefix = consecutive(data, base)
        if name == "longx01" and prefix >= first:
            raise ValueError("Unexpectedly matched original")
        if name in {"longx01r", "allocopen"} and (not first or prefix < first):
            raise ValueError("Replacement failed the pre-intervention check")
        sample = data[:25]
        decoder = np.median([x["front_stages"]["video_decode"] for x in sample])
        if name == "allocopen" and decoder >= 90:
            raise ValueError("Did not recover the original decoder clock")
        yield dict(
            name=name,
            n=len(data),
            opening=len(sample),
            same_origin=sum(x["sha"] == y["sha"] for x, y in zip(sample, base)),
            same_resume=sum(x["sha"] == y["sha"] for x, y in zip(sample, resumed)),
            common_prefix=prefix,
            before_action=first,
            decoder=decoder,
            denoise=np.median([x["front_stages"]["denoise"] for x in sample]),
            active=sample[0]["active"] / 2**30,
            reserved=sample[0]["reserved"] / 2**30,
            median_ms=np.median([x["ms"] for x in data]),
            late=sum(x["front"] > 640 for x in data)
            + sum(x["back"] > 640 for x in data),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--opening", action="store_true")
    args = p.parse_args()
    save(args.dest / "allocator.csv", list(report(args.root, not args.opening)))


if __name__ == "__main__":
    main()
