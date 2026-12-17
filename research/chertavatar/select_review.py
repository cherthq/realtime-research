"""Private presentation-rate comparisons for a cue and two natural restarts."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from phase1_review import write_comparison
from pulse_regions import array
from pulse_review import read

METHODS = {
    "joint": "Original",
    "bounded": "Current cue",
    "restore": "Full reset",
    "selective": "Selective",
    "uniform": "Uniform",
}


def export(folder, restart=None):
    dest = folder.parent / "review"
    dest.mkdir(mode=0o700, exist_ok=True)
    blocks = read(folder / "blocks.jsonl")
    for who in ("call07", "call02"):
        parts = []
        for a, label in METHODS.items():
            items = [
                r for r in blocks if r["arm"] == a and r["pair"] == who + "-170910"
            ]
            assert [r["i"] for r in items] == list(range(5))
            parts.append(
                (label, np.concatenate([array(folder, r["digest"]) for r in items]))
            )
        write_comparison(dest, parts, 0, 32, f"select-{who}", width=384)
    folder = restart or folder
    clips = read(folder / "clips.jsonl")
    for shift in (6, 24):
        parts = []
        for a, label in METHODS.items():
            (one,) = [
                r
                for r in clips
                if r["method"] == a
                and r["portrait"] == "call02"
                and r["shift"] == shift
            ]
            frames = np.load(
                folder / (one["digest"] + ".npy"), mmap_mode="r", allow_pickle=False
            )
            assert hashlib.sha256(frames).hexdigest() == one["digest"]
            parts.append((label, frames))
        write_comparison(dest, parts, 60 + shift, 39, f"select-{shift}", width=384)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("--restart-dir", type=Path)
    args = cli.parse_args()
    export(args.folder, args.restart_dir)
