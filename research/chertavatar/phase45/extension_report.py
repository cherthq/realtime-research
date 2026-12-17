"""Paired causal waveform extension, timing audit and sensitivity to cue grouping."""

import argparse
from pathlib import Path

import numpy as np

from . import tables
from .followup import verify_states
from .intervals import TRANSFER
from .report import effects


def verify_receipt(row):
    first, last = row["reads"]
    t = np.asarray(first["elapsed"], dtype=float)
    got = np.asarray(first["ticks"])
    if (
        t.shape != (4,)
        or t[0] != 0
        or not np.all(np.isfinite(t))
        or np.any(np.diff(t) < 0)
        or t[-1] > row["front"] + 0.01
        or not np.array_equal(got, np.minimum(23, 7 + np.floor(t / 40)))
        or first["updates"] != np.count_nonzero(np.diff(got))
        or "ticks" in last
    ):
        raise ValueError("Arrival clock gave the front packet impossible audio")
    return got


def stats(root):
    match = verify_states(root, "mixsplit:fast", "expand01:plain")
    if match["n"] != 192 or min(match["state"], match["rgb"]) != 192:
        raise ValueError("Base case changed")
    data = tables.lines(root / "expand01" / "blocks.jsonl")
    template = {(x["portrait"], x["i"]): x for x in data if x["method"] == "plain"}
    if len(data) != 3 * len(template):
        raise ValueError("Incomplete variants")
    for arm in ("plain", "expand", "paired"):
        matched = verify_states(root, "expand01:plain", "expand01:" + arm)
        rows = [x for x in data if x["method"] == arm]
        starts = []
        for x in rows:
            y = template[x["portrait"], x["i"]]
            if x["state"][2] != y["state"][2]:
                raise ValueError("Noise state changed")
            if arm == "expand" and any(
                any(a[k] != b[k] for k in ("count", "profile"))
                for a, b in zip(x["reads"], y["reads"], strict=True)
            ):
                raise ValueError("Changed the speaking profile during expansion")
            starts.append([7] * 4 if arm == "plain" else verify_receipt(x))
        s = np.array(starts)
        one, two = (np.array([x[k] for x in rows]) for k in ("front", "back"))
        yield dict(
            **matched,
            first_ms=np.median(one),
            first_p95=np.quantile(one, 0.95),
            other_ms=np.median(two),
            other_p95=np.quantile(two, 0.95),
            ms=np.median(one + two),
            p95=np.quantile(one + two, 0.95),
            late=np.sum(one > 640) + np.sum(two > 640),
            step1=np.median(s[:, 1]),
            step2=np.median(s[:, 2]),
            step3=np.median(s[:, 3]),
            extra_ms=40 * np.median(s[:, 3] - 7),
            max_ms=40 * np.max(s[:, 3] - 7),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    tables.save(args.out / "release.csv", stats(args.root))
    studies = [
        ("whole", "mixed extra", "full4", "eplain eexpand epaired", TRANSFER),
        ("increment", "extra", "eplain", "eexpand epaired", TRANSFER),
        ("cue", "cuemix extra", "ugrouped", "epaired", TRANSFER),
        ("joint", "extra", "eexpand", "epaired", TRANSFER),
    ]
    tables.save(args.out / "release_effect.csv", effects(args.root, studies))


if __name__ == "__main__":
    main()
