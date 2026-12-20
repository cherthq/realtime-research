"""An offline contact reel for each 4 x 4 x 4 silent-state comparison."""

import argparse
import csv
import hashlib
import itertools
import json
import subprocess
from collections import defaultdict

import numpy as np

from .follow_mouth import PEOPLE, SEEDS
from .follow_parts import manifest


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("points")
    a = p.parse_args()
    src = ROOT.parent / a.source
    pool = {
        (r["portrait"], r["anchor"], r["past"], r["seed"]): r
        for r in manifest(src / "clips.jsonl")
    }
    centers = defaultdict(list)
    with (ROOT.parent / a.points / "tracks.csv").open(newline="") as f:
        for q in csv.DictReader(f):
            if q["flip"] == "0" and q["ok"] == "1":
                centers[q["name"]].append((float(q["cx"]), float(q["cy"])))
    results = {}
    for key in PEOPLE:
        layout = np.empty((96, 224 * 8, 256 * 8, 3), dtype=np.uint8)
        digest = hashlib.sha256()
        for i, triple in enumerate(itertools.product(SEEDS, repeat=3)):
            item = pool.pop((key, *triple))
            obs = centers[item["name"]]
            if len(obs) < 80:
                raise ValueError("Missing crop center")
            x, y = np.clip(
                np.rint(np.median(obs, axis=0)), [128, 112], [384, 272]
            ).astype(int)
            frames = np.load(src / (item["name"] + ".npy"), allow_pickle=False)
            if (
                frames.shape != (96, 384, 512, 3)
                or hashlib.sha256(frames.tobytes()).hexdigest() != item["sha"]
            ):
                raise ValueError("Source hash mismatch")
            digest.update(bytes.fromhex(item["sha"]))
            row, col = divmod(i, 8)
            layout[:, row * 224 : (row + 1) * 224, col * 256 : (col + 1) * 256] = (
                frames[:, y - 112 : y + 112, x - 128 : x + 128]
            )
        out = ROOT / (key + ".mp4")
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-n",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-s",
            "2048x1792",
            "-pix_fmt",
            "rgb24",
            "-r",
            "25",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "15",
            "-threads",
            "4",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for frame in layout:
                proc.stdin.write(memoryview(frame))
            proc.stdin.close()
            if proc.wait():
                raise ValueError("Failed to encode source study")
        results[key] = {
            "sha": hashlib.sha256(out.read_bytes()).hexdigest(),
            "input": digest.hexdigest(),
        }
        del layout
    if pool:
        raise ValueError("Unused cells")
    (ROOT / "complete.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
