"""Private frame comparison at the same offset after each 1.28-second block."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from phase1_review import write_comparison
from pulse_regions import array


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def export(folder):
    dest = folder.parent / "review"
    dest.mkdir(mode=0o700, exist_ok=True)
    pulses = read(folder / "pulses.jsonl")
    for who in ("call07", "call02"):
        group = {
            (r["arm"], r["i"]): r["digest"]
            for r in pulses
            if r["pair"] == who + "-170910"
        }
        strips = []
        for title, arm, show_delta in [
            ("Original", "joint", False),
            ("Both streams", "bounded", False),
            ("Difference x4", "bounded", True),
            ("Lower face", "mouth", False),
            ("Difference x4", "mouth", True),
        ]:
            tiles = []
            for i in range(5):
                img = array(folder, group[(arm, i)])[28]
                if show_delta:
                    orig = array(folder, group[("joint", i)])[28]
                    img = cv2.convertScaleAbs(cv2.absdiff(img, orig), alpha=4)
                tile = cv2.copyMakeBorder(
                    cv2.resize(img, (276, 207), interpolation=cv2.INTER_AREA),
                    30,
                    0,
                    0,
                    0,
                    cv2.BORDER_CONSTANT,
                    value=(20, 26, 34),
                )
                cv2.putText(
                    tile,
                    f"{title}   {1.12 + 1.28 * i:.2f} s",
                    (10, 21),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (236, 241, 250),
                    1,
                    cv2.LINE_AA,
                )
                tiles.append(tile)
            strips.append(np.hstack(tiles))
        assert cv2.imwrite(
            str(dest / f"history-{who}.jpg"),
            cv2.cvtColor(np.vstack(strips), cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 96],
        )
    clips = read(folder / "clips.jsonl")
    for shift in (6, 24):
        parts = []
        for arm, label in [
            ("joint", "Original"),
            ("bounded", "Both streams"),
            ("video", "Video only"),
            ("mouth", "Lower face"),
        ]:
            (row,) = [
                x
                for x in clips
                if x["method"] == arm
                and x["portrait"] == "call02"
                and x["shift"] == shift
            ]
            a = np.load(
                folder / (row["digest"] + ".npy"), mmap_mode="r", allow_pickle=False
            )
            assert hashlib.sha256(a).hexdigest() == row["digest"]
            parts.append((label, a))
        write_comparison(dest, parts, 60 + shift, 39, f"pulse-{shift}", width=448)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    export(p.parse_args().folder)
