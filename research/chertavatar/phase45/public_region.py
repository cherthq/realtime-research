"""Determine whether a normal full-frame mean hides large local changes.

No biometric descriptors are retained. Location is used only to summarize
photometry inside a tracked central face polygon.
"""

import argparse
import json
from multiprocessing import get_context

import numpy as np

from .external_read import read, samples
from .intervals import write


def properties(rgb):
    if rgb.ndim != 2 or rgb.dtype != np.uint8 or rgb.shape[1] != 3 or len(rgb) < 64:
        raise ValueError("Expected at least 64 color samples")
    x = rgb.astype(np.float32)
    value = x.mean(axis=1)
    # Neutral intensity changes cancel before measuring spatial colour spread.
    residual = x - value[:, None]
    m = residual.mean(axis=0)
    spread = np.sqrt(np.square(residual - m).mean())
    return (
        float(value.mean()),
        float(np.mean(value >= 220)),
        float(np.mean(x.max(axis=1) >= 250)),
        float(spread),
        *map(float, m),
    )


def local(frame, mesh):
    import cv2

    matches = mesh.process(frame).multi_face_landmarks
    if not matches:
        return None
    landmarks = matches[0].landmark
    h, w = frame.shape[:2]
    points = np.array(
        [
            (landmarks[n].x * w, landmarks[n].y * h)
            for n in (10, 67, 54, 127, 234, 172, 149, 152, 378, 397, 454, 356, 284, 297)
        ],
        dtype=np.float32,
    )
    # Move the contour inward to reduce boundary contamination from hair.
    midpoint = points.mean(axis=0)
    interior = np.rint(midpoint + 0.8 * (points - midpoint)).astype(np.int32)
    if (interior < 0).any() or (interior >= [w, h]).any():
        return None
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(interior), 1)
    if mask.sum() < 256:
        return None
    return properties(frame[mask > 0])


def collect(args):
    import cv2
    import mediapipe as mp

    cv2.setNumThreads(1)
    src, item, blocks = args
    fields = ("light", "pale", "hot", "spread", "r", "g", "b")
    points = []
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as mesh:
        for t, x in samples(src, item, blocks, True):
            if t % 4:
                continue
            stat = local(x, mesh)
            points.append(
                dict(
                    job=src.name,
                    key=item["key"],
                    t=t,
                    ok=int(stat is not None),
                    **dict(zip(fields, stat or [None] * len(fields), strict=True)),
                )
            )
    return points


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+")
    p.add_argument("--processes", type=int, default=5)
    a = p.parse_args()
    jobs = []
    for job in a.jobs:
        folder = ROOT.parent / job
        jobs.extend((folder, item, blocks) for _, item, blocks in read(folder))
    if len(jobs) != 20 * len(a.jobs) or len(a.jobs) != len(set(a.jobs)):
        raise ValueError("Incomplete video sample")
    with get_context("spawn").Pool(a.processes) as pool:
        rows = [r for group in pool.imap(collect, jobs) for r in group]
    write(ROOT / "regions.csv", rows)
    (ROOT / "complete.json").write_text(json.dumps(dict(jobs=a.jobs, n=len(rows))))


if __name__ == "__main__":
    main()
