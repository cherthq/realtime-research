"""Quantify incomplete pixel equivalence on private renders, without another GPU pass."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from inputs import ROOT


def pixels(before, after):
    if (
        before.shape != after.shape
        or before.dtype != np.uint8
        or after.dtype != np.uint8
    ):
        raise ValueError("Pixel comparison mismatch")
    d = np.abs(after.astype(np.int16) - before)
    return {
        "mae": float(d.mean()),
        "max": int(d.max()),
        "changed": float(np.count_nonzero(d) / d.size),
        "frame_max_mae": float(d.mean((1, 2, 3)).max()),
        "channels_gt2": float(np.count_nonzero(d > 2) / d.size),
    }


def compare(path, ref):
    groups = defaultdict(dict)
    clips = (path / "clips.jsonl").read_text().splitlines()
    done = json.loads((path / "complete.json").read_text())
    assert len(clips) == done["clips"]
    for line in clips:
        r = json.loads(line)
        g = groups[(r["key"], r["shift"])]
        assert r["method"] not in g
        g[r["method"]] = r

    def data(row):
        return np.load(
            path / (row["digest"] + ".npy"), mmap_mode="r", allow_pickle=False
        )

    for (name, shift), g in groups.items():
        source = g[ref]
        before = data(source)
        for method, v in g.items():
            assert source["noise_sha"] == v["noise_sha"]
            if method == ref:
                continue
            yield {
                "key": name,
                "shift": shift,
                "method": method,
                "control": ref,
                "same_full_rgb": source["full_sha"] == v["full_sha"],
                "same_last_state": source["latent_sha"] == v["latent_sha"],
                **pixels(before, data(v)),
            }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("job", type=Path)
    p.add_argument("--reference", default="checkpoint")
    args = p.parse_args()
    pairs = list(compare(ROOT.parent / args.job, args.reference))
    (ROOT / "diff.json").write_text(json.dumps(pairs, indent=1))
    (ROOT / "complete.json").write_text(json.dumps({"pairs": len(pairs)}))
    print("Compared", len(pairs))


if __name__ == "__main__":
    main()
