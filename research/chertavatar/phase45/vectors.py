"""Measure signed shoulder motion against background at both clocks."""

import argparse
import csv
import json
import multiprocessing
import os
from pathlib import Path

import numpy as np

from phase4.shoulder_path import calibration, load
from phase4.torso import GRID, LUT, drift

from .design import DEVELOPMENT, TRANSFER


def run(spec):
    import cv2
    import mediapipe as mp
    import score
    from inputs import ROOT

    from .landmarks import OLD

    cv2.setNumThreads(1)
    who, arm = spec
    if arm in OLD:
        src, sub = OLD[arm]
        base = Path(os.environ["CHERT_PREV"])
    else:
        arm, src, sub = arm.split(":")
        base = ROOT.parent
    source = base / src
    if not (source / "complete.json").exists():
        raise ValueError("Incomplete run")
    profile = json.loads((source / "protocol.json").read_text())
    count = profile.get("blocks", 24)
    if count not in (12, 24):
        raise ValueError("Unsupported clock")
    movie = load(source, who, sub, blocks=count)
    clocks = {"raw": (-1, None, None), "display": (-1, None, None)}
    lastface = None
    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh,
        mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0) as seg,
        (ROOT / f"{who}-{arm}.csv").open("x", newline="") as out,
    ):
        w = csv.writer(out)
        w.writerow(
            ["clock", "a", "b", "support", "speed", "lx", "ly", "rx", "ry", "bx", "by"]
        )
        for t, frame in enumerate(movie):
            im = cv2.LUT(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), LUT)
            if t % 4 == 0:
                lastface = score.sample(frame, mesh)
                zone = score.zone(frame, lastface, seg, step=GRID) if lastface else None
            for clock, (prev, image, band) in clocks.items():
                if clock == "display" and (t + 89) % 25 == 24:
                    continue
                if prev >= 0:
                    v = []
                    size, y = 0, None
                    if band is not None:
                        _, _, counts, y = drift(image, im, band, t - prev, vectors=v)
                        size = min(counts)
                    z = list(np.ravel(v)) if v else [None] * 6
                    w.writerow([clock, prev, t, size, y, *z])
                clocks[clock] = t, im, zone
    print(who, arm, flush=True)


def main():
    from inputs import ROOT

    from .landmarks import OLD

    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=list(OLD))
    ap.add_argument("--portraits", nargs="+", default=DEVELOPMENT + TRANSFER)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    checks = calibration()
    jobs = [(key, arm) for key in a.portraits for arm in a.arms]
    with multiprocessing.get_context("spawn").Pool(a.jobs) as pool:
        pool.map(run, jobs, chunksize=1)
    (ROOT / "complete.json").write_text(json.dumps(dict(**vars(a), checks=checks)))


if __name__ == "__main__":
    main()
