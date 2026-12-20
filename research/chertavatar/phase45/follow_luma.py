"""Re-read existing raw pixels to check brightness boundaries at source rate."""

import argparse
import csv
import hashlib
import json

import numpy as np

from .follow_parts import manifest


def brightness(path, digest, n):
    rgb = np.load(path, allow_pickle=False)
    if (
        rgb.shape != (n, 384, 512, 3)
        or rgb.dtype != np.uint8
        or hashlib.sha256(rgb.tobytes()).hexdigest() != digest
    ):
        raise ValueError("Unverified image series")
    value = rgb[:, 2::4, 2::4].mean(axis=(1, 2))
    return value @ np.array([0.299, 0.587, 0.114])


def inputs(src):
    if (src / "clips.jsonl").is_file():
        for r in manifest(src / "clips.jsonl"):
            if r["past"] or r["future"]:
                continue
            values = brightness(src / (r["name"] + ".npy"), r["sha"], 96)
            yield r["portrait"], r["arm"], r["seed"], r["sha"], values
    else:
        spec = json.loads((src / "protocol.json").read_text())
        if not spec["trim"]:
            raise ValueError("Expected short decoder")
        rows = manifest(src / "blocks.jsonl")
        for who in sorted({q["portrait"] for q in rows}):
            blocks = [q for q in rows if q["portrait"] == who]
            if [q["i"] for q in blocks] != list(range(24)) or any(
                q["method"] != "fast" for q in blocks
            ):
                raise ValueError("Wrong blocks")
            values = np.concatenate(
                [
                    brightness(src / f"{who}-fast-{q['i']}.npy", q["sha"], 32)
                    for q in blocks
                ]
            )
            proof = hashlib.sha256(
                b"".join(bytes.fromhex(q["sha"]) for q in blocks)
            ).hexdigest()
            yield who, "short512", spec["seed"], proof, values


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+")
    a = p.parse_args()
    checks = []
    with (ROOT / "series.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["job", "portrait", "arm", "seed", "tick", "y"])
        for job in a.jobs:
            for who, arm, seed, proof, values in inputs(ROOT.parent / job):
                w.writerows((job, who, arm, seed, i, y) for i, y in enumerate(values))
                checks.append(
                    {
                        "job": job,
                        "portrait": who,
                        "arm": arm,
                        "seed": seed,
                        "sha": proof,
                    }
                )
    (ROOT / "complete.json").write_text(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
