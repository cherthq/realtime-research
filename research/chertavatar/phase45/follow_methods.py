"""Produce three synchronized 512 × 384 panels from raw release windows.

The film is for viewing. The plotted values always refer to the original RGB.
"""

import argparse
import hashlib
import json
import subprocess

import numpy as np

from .follow_parts import manifest
from .follow_scope import rgb


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("whole")
    p.add_argument("split04")
    p.add_argument("split09")
    p.add_argument("pairs")
    cfg = p.parse_args()
    jobs = json.loads((ROOT.parent / cfg.pairs / "complete.json").read_text())
    data = []
    for job in jobs:
        k = job["portrait"]
        split = ROOT.parent / {"call04": cfg.split04, "call09": cfg.split09}[k]
        items = [
            (ROOT.parent / cfg.whole, "whole-" + k),
            (split, "plain"),
            (split, "trim"),
        ]
        sources = [
            (
                p,
                {
                    r["i"]: r
                    for r in manifest(p / "decodes.jsonl")
                    if r["arm"] == method
                },
            )
            for p, method in items
        ]
        first = job["source"]
        clip = ROOT / f"{k}-{first}.mp4"
        _, plain, trim = sources
        if job["lead"] != 16:
            raise ValueError("Wrong paired lead")
        options = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1536x384",
            "-r",
            "25",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-preset",
            "veryfast",
            "-threads",
            "4",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(clip),
        ]
        proof = [hashlib.sha256() for _ in sources]
        with subprocess.Popen(options, stdin=subprocess.PIPE) as enc:
            for i in range(first - 1, first + 12):
                if plain[1][i]["latents"] != trim[1][i]["latents"]:
                    raise ValueError("Not the same decoder input")
                pictures = []
                for (folder, x), h in zip(sources, proof, strict=True):
                    y = rgb(folder, x[i])
                    h.update(bytes.fromhex(x[i]["sha"]))
                    pictures.append(y[16:] if i == first - 1 else y)
                enc.stdin.write(np.concatenate(pictures, axis=2).tobytes())
            enc.stdin.close()
            if enc.wait():
                raise ValueError("Encoding failure")
        data.append(
            {
                "portrait": k,
                "source": first,
                "lead": 16,
                "clip": clip.name,
                "input_sha": [x.hexdigest() for x in proof],
                "sha": hashlib.sha256(clip.read_bytes()).hexdigest(),
            }
        )
    (ROOT / "complete.json").write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
