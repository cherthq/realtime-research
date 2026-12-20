"""Encode a single clock for paired visual inspection of history intervention arms."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from .follow_color import cover
from .follow_regions import frames


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("studies", nargs="+", type=Path)
    p.add_argument("--lead", type=int, default=0, choices=[0, 16])
    p.add_argument(
        "--components",
        type=Path,
        help="Show channel means and spatial residuals side by side",
    )
    a = p.parse_args()
    results = []
    for study in a.studies:
        folder = ROOT.parent / study
        key = json.loads((folder / "protocol.json").read_text())["portrait"]
        trials = json.loads((folder / "complete.json").read_text())["trials"]
        records = [
            json.loads(s) for s in (folder / "decodes.jsonl").read_text().splitlines()
        ]
        by_id = {(q["arm"], q["i"]): q for q in records}
        source = folder
        if a.components:
            source = ROOT.parent / a.components
            extra = [
                json.loads(s)
                for s in (source / "decodes.jsonl").read_text().splitlines()
            ]
            by_id.update({(q["arm"], q["i"]): q for q in extra})
        for number in sorted({int(s.split("-")[1]) for s in trials}):
            arms = [
                f"{s}-{number}" for s in ["restart", "healthy", "control", "reverse"]
            ]
            if a.components:
                arms = [
                    f"{key}-{component}-{role}-{number}"
                    for role in ("healthy", "reverse")
                    for component in ("mean", "spatial")
                ]
            order = [[i for n, i in by_id if n == arm] for arm in arms]
            if (
                any(len(k) != 12 for k in order)
                or order[0] != order[1]
                or order[2] != order[3]
            ):
                raise ValueError("Different clocks or missing branch")
            stem = f"{study.name}-{number}.mp4"
            clip = ROOT / stem
            command = [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1024x768",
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
            with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
                heads = []
                if a.lead:
                    preceding = [
                        frames(folder, [order[j][0] - 1], "plain", by_id)[-a.lead :]
                        for j in [0, 2]
                    ]
                    heads = [cover(k).tolist() for k in preceding]
                    same = np.concatenate(preceding, axis=1)
                    proc.stdin.write(np.concatenate([same, same], axis=2).tobytes())
                for steps in zip(*order, strict=True):
                    images = [
                        frames(source, [i], arm, by_id)
                        for i, arm in zip(steps, arms, strict=True)
                    ]
                    packed = np.concatenate(
                        [
                            np.concatenate(images[:2], axis=2),
                            np.concatenate(images[2:], axis=2),
                        ],
                        axis=1,
                    )
                    proc.stdin.write(packed.tobytes())
                proc.stdin.close()
                if proc.wait():
                    raise ValueError("Encoder failed")
            results.append(
                {
                    "job": study.name,
                    "portrait": key,
                    "clip": stem,
                    "arms": arms,
                    "source": order[0][0],
                    "donor": order[2][0],
                    "lead": a.lead,
                    "initial": heads,
                    "sha": hashlib.sha256(clip.read_bytes()).hexdigest(),
                }
            )
            print(stem, flush=True)
    (ROOT / "complete.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
