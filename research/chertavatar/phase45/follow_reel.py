"""Private synchronized review of the five continuations, 25 Hz without sound."""

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from .follow_mouth import PEOPLE, SEEDS


def source(src, meta, name):
    with (src / "tracks.csv").open(newline="") as inp:
        valid = [
            q
            for q in csv.DictReader(inp)
            if q["name"] == name and q["flip"] == "0" and q["ok"] == "1"
        ]
    if len(valid) < 80:
        raise ValueError("Missing face")
    frame = np.load(meta / f"{name}.npy", allow_pickle=False)
    (info,) = [
        json.loads(q)
        for q in (meta / "clips.jsonl").read_text().splitlines()
        if json.loads(q)["name"] == name
    ]
    if hashlib.sha256(frame.tobytes()).hexdigest() != info["sha"]:
        raise ValueError("Clip drift")
    x, y = [round(np.median([float(q[f]) for q in valid])) for f in ("cx", "cy")]
    x, y = int(np.clip(x, 128, 384)), int(np.clip(y, 112, 272))
    return frame[:, y - 112 : y + 112, x - 128 : x + 128].copy()


def main():
    import cv2
    from inputs import ROOT

    p = argparse.ArgumentParser()
    for name in ["split", "faces", "whole", "control"]:
        p.add_argument(name, type=Path)
    a = p.parse_args()
    d = ROOT.parent
    for key in PEOPLE:
        file = ROOT / f"{key}.mp4"
        args = [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-s",
            "1280x1024",
            "-pix_fmt",
            "rgb24",
            "-r",
            "25",
            "-i",
            "pipe:0",
            "-threads",
            "4",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(file),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
            for j, seed in enumerate(SEEDS):
                stem = f"{key}-{seed}"
                cols = [source(d / a.control, d / a.whole, stem + "-whole")]
                cols.extend(
                    source(d / a.faces, d / a.split, stem + "-" + flag)
                    for flag in ("0-0", "1-0", "0-1", "1-1")
                )
                row = np.full((96, 256, 1280, 3), 16, dtype=np.uint8)
                row[:, :224] = np.concatenate(cols, axis=2)
                for t in range(96):
                    for c, label in enumerate(
                        [
                            "Whole quiet",
                            "Split quiet",
                            "After voice",
                            "Quiet to voice",
                            "Voice to voice",
                        ]
                    ):
                        color = (
                            (130, 220, 192)
                            if c >= 3 and 32 <= t < 54
                            else (222, 224, 229)
                        )
                        if c == 0:
                            label = f"{seed}  {label}"
                        if c == 4:
                            label += f"  {t:02}"
                        cv2.putText(
                            row[t],
                            label,
                            (c * 256 + 16, 246),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.54,
                            color,
                            1,
                            cv2.LINE_AA,
                        )
                if j == 0:
                    screen = np.empty((96, 1024, 1280, 3), dtype=np.uint8)
                screen[:, j * 256 : j * 256 + 256] = row
            for rgb in screen:
                proc.stdin.write(rgb.tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Encoding failed")
        print(file.name, flush=True)
    (ROOT / "complete.json").write_text(
        json.dumps(
            {
                k: hashlib.sha256((ROOT / (k + ".mp4")).read_bytes()).hexdigest()
                for k in PEOPLE
            }
        )
    )


if __name__ == "__main__":
    main()
