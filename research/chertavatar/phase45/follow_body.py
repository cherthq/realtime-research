"""Body-motion negative control on the same 96-frame silence and onset clips."""

import argparse
import csv
import hashlib
import json
from multiprocessing import get_context

import numpy as np

from phase4.torso import GRID, LUT, drift

from .movement import observations


def measure(pair):
    import cv2
    import mediapipe as mp
    import score

    folder, r = pair
    x = np.load(folder / (r["name"] + ".npy"), allow_pickle=False)
    if (
        x.shape != (96, 384, 512, 3)
        or hashlib.sha256(x.tobytes()).hexdigest() != r["sha"]
    ):
        raise ValueError("Invalid continuation")
    cv2.setNumThreads(1)
    states = {name: None for name in ("raw", "display")}
    paths = {key: [] for key in states}
    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh,
        mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0) as seg,
    ):
        for t, frame in enumerate(x):
            image = cv2.LUT(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), LUT)
            if not t % 4:
                face = score.sample(frame, mesh)
                zone = score.zone(frame, face, seg, step=GRID) if face else None
            for clock, prev in states.items():
                if clock == "display" and (t + 89 + 64) % 25 == 24:
                    continue
                if prev:
                    tick, y, region = prev
                    vectors = []
                    pixels, speed = 0, np.nan
                    if region is not None:
                        _, _, support, speed = drift(
                            y, image, region, t - tick, vectors=vectors
                        )
                        pixels = min(support)
                    point = list(np.ravel(vectors)) if vectors else [np.nan] * 6
                    paths[clock].append((tick, t, pixels, speed, *point))
                states[clock] = t, image, zone
    dtype = [
        (name, "f8")
        for name in ["a", "b", "support", "speed", "lx", "ly", "rx", "ry", "bx", "by"]
    ]
    results = []
    for clock, path in paths.items():
        result = observations(np.asarray(path, dtype=dtype))
        keep = {
            n: v
            for n, v in result.items()
            if n in ("valid", "n", "net8", "net32", "net64", "travel8", "rest_err")
        }
        results.append(dict(name=r["name"], clock=clock, **keep))
    return results


def main():
    from inputs import ROOT

    from phase4.shoulder_path import calibration

    p = argparse.ArgumentParser()
    p.add_argument("sources", nargs="+")
    a = p.parse_args()
    data = []
    for label in a.sources:
        folder = ROOT.parent / label
        data.extend(
            (folder, json.loads(t))
            for t in (folder / "clips.jsonl").read_text().splitlines()
        )
    check = calibration()
    with get_context("spawn").Pool(5) as w:
        rows = [r for pair in w.imap(measure, data) for r in pair]
    with (ROOT / "body.csv").open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=sorted({k for q in rows for k in q}))
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "complete.json").write_text(
        json.dumps({"rows": len(rows), "calibration": check})
    )


if __name__ == "__main__":
    main()
