"""Compare image changes at a join with motion inside the same clip.

All images are raw pre-encoder RGB. Geometry and naturalness have separate
tests. Lower global movement alone is not evidence of better boundaries.
"""

import argparse
import json

import cv2
import numpy as np
from inputs import ROOT
from score import append, rows, sha


def changes(video, offset, stride=16):
    luma = np.stack([cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in video])
    crop = luma[:, 64:280, 128:384]
    wall = luma[:, 26:117, 378:483]
    delta = np.diff(luma.astype(np.int16), axis=0)
    velocity = np.abs(delta).mean((1, 2))
    acceleration = np.abs(np.diff(delta, axis=0)).mean((1, 2))
    details = np.array([np.abs(cv2.Laplacian(f, cv2.CV_32F)).mean() for f in crop])
    y = luma.mean((1, 2))
    face_motion = np.abs(delta[:, 64:280, 128:384]).mean((1, 2))
    bg_motion = np.abs(np.diff(wall.astype(np.int16), axis=0)).mean((1, 2))
    cap = np.flatnonzero((89 + offset + np.arange(len(luma))) % 25 != 24)

    def at(t):
        i = int(np.searchsorted(cap, t))
        if i < 1 or i >= len(cap):
            return None
        a, b = cap[i - 1], cap[i]
        return float(cv2.absdiff(luma[a], luma[b]).mean() / (b - a))

    items = []
    for t in range(3, len(y) - 9):
        if (t + offset) % stride:
            continue
        internal = velocity[t + 5 : t + 9]
        items.append(
            {
                "t": t,
                "type": "quarter"
                if (t + offset) % 16
                else "mid"
                if (t + offset) % 32
                else "block",
                "jump": float(velocity[t - 1]),
                "visible": at(t),
                "face": float(face_motion[t - 1]),
                "bg": float(bg_motion[t - 1]),
                "flash": float(abs(y[t] - y[t - 1])),
                "turn": float(acceleration[t - 2 : t].mean()),
                "next": float(velocity[t : t + 6].max()),
                "next_acc": float(acceleration[t : t + 6].max()),
                "area": float(velocity[t - 1 : t + 8].sum()),
                "max9": float(velocity[t - 1 : t + 8].max()),
                "inside": float(np.median(internal)),
                "edge": float(np.median(details[t : t + 4])),
            }
        )
    return {
        "boundaries": items,
        "detail": float(np.median(details)),
        "brightness_std": float(np.std(y)),
        "velocity": float(np.mean(velocity)),
        "acceleration": float(np.mean(acceleration)),
        "luma_step_p95": float(np.percentile(abs(np.diff(y)), 95)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+")
    args = p.parse_args()
    count = 0
    for job in args.jobs:
        path = ROOT.parent / job
        clips = rows(path / "clips.jsonl")
        assert len(clips) == json.loads((path / "complete.json").read_text())["clips"]
        for r in clips:
            video = np.load(
                path / (r["digest"] + ".npy"), mmap_mode="r", allow_pickle=False
            )
            assert sha(video) == r["digest"]
            data = changes(
                video,
                r["offset"],
                8 if "first_sha" in r or r.get("first_ticks") == 15 else 16,
            )
            meta = {k: r[k] for k in ("key", "method", "shift", "digest", "stress")}
            append("seams.jsonl", {"job": job, **meta, **data})
            count += 1
    (ROOT / "complete.json").write_text(json.dumps({"clips": count}))
    print("Scored", count)


if __name__ == "__main__":
    main()
