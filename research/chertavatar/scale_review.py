"""Make private visual checks from the per-block samples only."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from phase1_review import write_comparison


def export(root, name, labels, folders, blocks, face=False):
    dest = root / "review"
    dest.mkdir(exist_ok=True, mode=0o700)
    rows = []
    for label, folder in zip(labels, folders, strict=True):
        tiles = []
        for i in blocks:
            frame = np.load(
                root / folder / f"b{i}.npy", mmap_mode="r", allow_pickle=False
            )[0]
            if face:
                # Identical normalized crop, shown at the largest native scale.
                unit = frame.shape[1] // 16
                frame = frame[unit : 9 * unit, 2 * unit : 12 * unit]
            size = (480, 384) if face else (320, 240)
            interp = cv2.INTER_CUBIC if frame.shape[1] < size[0] else cv2.INTER_AREA
            img = cv2.resize(frame, size, interpolation=interp)
            tile = cv2.copyMakeBorder(
                img, 36, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 30, 35)
            )
            cv2.putText(
                tile,
                f"{label}    {i * 1.28:.1f} s",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (242, 244, 248),
                1,
                cv2.LINE_AA,
            )
            tiles.append(tile)
        rows.append(np.hstack(tiles))
    image = cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(dest / name), image, [cv2.IMWRITE_JPEG_QUALITY, 96]):
        raise OSError(name)


def check_wall(root):
    """Post hoc check on two static patches in the call07 scene."""
    with (root / "review" / "patches.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["method", "cycle", "seconds", "wall", "lamp", "frame", "shirt_chroma"]
        )
        for name, folder in [("original", "two"), ("bounded", "scale512")]:
            trace = []
            for i in range(480):
                a = np.load(
                    root / folder / f"b{i}.npy", mmap_mode="r", allow_pickle=False
                )
                assert a.shape[0] in (8, 32) and a.shape[1:] == (384, 512, 3)
                for rgb in a[:: len(a) // 8]:
                    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    r, g, b = rgb[328:365, 305:340].mean((0, 1))
                    trace.append(
                        [
                            y[20:135, 390:490].mean(),
                            y[15:90, 10:85].mean(),
                            y.mean(),
                            r - g,
                            b - g,
                        ]
                    )
            trace = np.asarray(trace)
            d = np.median(trace.reshape(96, 40, 5), axis=1) - np.median(
                trace[40:400], axis=0
            )
            for i, row in enumerate(d):
                writer.writerow(
                    [name, i, round(i * 6.4, 1), *row[:3], np.linalg.norm(row[3:])]
                )
            indices = [
                int(np.argmin(d[:, 2])),
                int(np.argmax(np.linalg.norm(d[:, 3:], axis=1))),
            ]
            print(
                name, "wall, lamp, frame, R-G, B-G shifts", indices, d[indices].round(2)
            )
            print("wall range", d[:, 0].min(), d[:, 0].max())
    export(
        root,
        "worst.jpg",
        ["Original", "Bounded"],
        ["two", "scale512"],
        [5, 110, 305, 430, 455],
    )


def compare_restarts(root):
    # Keep the original labels and word region fixed across the three renders.
    for who in ("call07", "call02"):
        items = []
        for w in (512, 640, 768):
            f = root / f"scale{w}"
            rows = map(json.loads, (f / "clips.jsonl").read_text().splitlines())
            (row,) = [
                r
                for r in rows
                if r["portrait"] == who and r["method"] == "bounded" and r["shift"] == 6
            ]
            assert row["offset"] == 66 and round(row["pause"][1] * 25) == 39
            arr = np.load(
                f / (row["digest"] + ".npy"), mmap_mode="r", allow_pickle=False
            )
            assert hashlib.sha256(arr).hexdigest() == row["digest"]
            items.append((f"{w} x {w * 3 // 4}", arr))
        write_comparison(root / "review", items, 66, 39, "scale-" + who, width=640)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--scale", action="store_true")
    parser.add_argument("--clips", action="store_true")
    args = parser.parse_args()
    if args.clips:
        compare_restarts(args.root)
    if args.scale:
        export(
            args.root,
            "resolution.jpg",
            ["512 x 384", "640 x 480", "768 x 576"],
            ["scale512", "scale640", "scale768"],
            [0, 8, 19],
            face=True,
        )
    else:
        export(
            args.root,
            "stability.jpg",
            ["Original", "Bounded"],
            ["two", "scale512"],
            [0, 195, 225, 255, 475],
        )

        check_wall(args.root)
