"""Build a sparse silent review and a second check on measured lip movement.

Only previously saved samples, no interpolation. Use mirrored input and the
outer eyes and nose to register a *fixed* region. The pixel measure does not
use any lip landmarks. The mirror gap still uses the same detector family
as the controller. These are sensitivity checks, not independent labels.
"""

import argparse
import json
import subprocess

import cv2
import numpy as np

from .feedback import ARMS

REFERENCE = np.array([[24, 31], [88, 31], [56, 69]], np.float32)


def observed(mesh, frame):
    flipped = np.ascontiguousarray(frame[:, ::-1])
    faces = mesh.process(flipped).multi_face_landmarks
    if not faces:
        raise ValueError("Need a complete paired track")
    p = np.array([(v.x * 512, v.y * 384) for v in faces[0].landmark], np.float32)
    transform = cv2.getAffineTransform(p[[33, 263, 1]], REFERENCE)
    grey = cv2.cvtColor(flipped, cv2.COLOR_RGB2GRAY)
    face = cv2.warpAffine(grey, transform, (112, 112)).astype(np.float32)
    gap = np.linalg.norm(p[13] - p[14]) / max(1.0, np.linalg.norm(p[61] - p[291]))
    return face, float(gap)


def changed(before, face):
    delta = face - before
    skin = np.hstack((delta[52:84, 4:24], delta[52:84, 88:108]))
    lip = delta[76:109, 28:84]
    bias = np.median(skin)
    return float(np.abs(lip - bias).mean()), float(np.abs(skin - bias).mean())


def save_movie(path, left, right):
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1024x384",
        "-framerate",
        "25/4",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "15",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for a, b in zip(left, right, strict=True):
            proc.stdin.write(np.concatenate((a, b), axis=1).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise ValueError("Failed to write review")


def collect(root, mesh, job, key, arms):
    import score

    from phase3.score_rollout import load

    src = root.parent / job
    rows = score.rows(src / "blocks.jsonl")
    done = json.loads((src / "complete.json").read_text())
    idx = {(r["method"], r["i"]): r for r in rows}
    if (
        len(idx) != len(rows)
        or done["n"] != len(rows)
        or {r["portrait"] for r in rows} != {key}
    ):
        raise ValueError("Different silent trajectory")
    left = None
    for name in arms:
        video = []
        series = []
        previous = None
        for i in range(48):
            r = idx[name, i]
            if r["noise"] != idx["balance", i]["noise"]:
                raise ValueError("Unpaired trajectory")
            raw = load(src, f"{key}-{name}-{i}", r["sha"])
            for j, rgb in enumerate(raw):
                face, gap = observed(mesh, rgb)
                lip, skin = changed(face if previous is None else previous, face)
                previous = face
                score.append(
                    "points.jsonl",
                    {
                        "key": key,
                        "method": name,
                        "sample": 8 * i + j,
                        "gap": gap,
                        "lip": lip,
                        "skin": skin,
                    },
                )
                video.append(rgb)
                series.append(gap)
        if name == "balance":
            left = (video, series)
        else:
            title = key + "-" + name.lower()
            save_movie(root / (title + ".mp4"), left[0], video)
            score.append(
                "clips.jsonl",
                {
                    "key": key,
                    "method": name,
                    "title": title,
                    "series": [left[1], series],
                },
            )
        print(key, name, flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("study", choices=("pulseidle", "aimrest"))
    args = cli.parse_args()
    from phase3.score_rollout import ROOT, mp

    arms = ARMS if args.study == "pulseidle" else ARMS[:2]
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, refine_landmarks=True
    ) as mesh:
        for suffix, who in (("", "call02"), ("2", "call07")):
            collect(ROOT, mesh, args.study + suffix, who, arms)
    (ROOT / "complete.json").write_text(
        json.dumps(
            {
                "study": args.study,
                "clips": (len(arms) - 1) * 2,
                "rows": 2 * 384 * len(arms),
                "release": False,
                "stride": 4,
            }
        )
    )


if __name__ == "__main__":
    main()
