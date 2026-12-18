"""Second view of the private trajectory samples. Do not write any image or identity."""

import argparse
import csv
import hashlib
import json
from multiprocessing import get_context

import numpy as np

from .drift import validate
from .horizon import sample
from .landmarks import sample as landmark


def process(job):
    import cv2
    import mediapipe as mp
    from inputs import ROOT

    cv2.setNumThreads(1)
    src = ROOT.parent / job
    spec, done, blocks = validate(src)
    if spec["seconds"] != (900 if spec.get("mixture", False) else 1800):
        raise ValueError("Wrong length for this session")
    recorded = 0
    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        ) as mesh,
        (ROOT / (job + ".csv")).open("x", newline="") as file,
    ):
        out = csv.DictWriter(
            file, fieldnames=("job", "key", "i", "j", "ok", "left", "right", "gape")
        )
        out.writeheader()
        for i, block in enumerate(blocks):
            frames = np.load(src / f"sample-{i}.npy", allow_pickle=False)
            if hashlib.sha256(frames.tobytes()).hexdigest() != block["sampled"]:
                raise ValueError("Private frame hash mismatch")
            for j, rgb in zip(sample(i, len(blocks)), frames, strict=True):
                entry = landmark(mesh, rgb, True)
                out.writerow(
                    dict(
                        job=job,
                        key=spec["portrait"],
                        i=i,
                        j=j,
                        **{k: entry.get(k) for k in ("ok", "left", "right", "gape")},
                    )
                )
                recorded += 1
    if recorded != done["selected"]:
        raise ValueError("Unexpected sample clock")
    print(job, recorded, flush=True)
    return recorded


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+")
    a = p.parse_args()
    if len(set(a.jobs)) != len(a.jobs):
        raise ValueError("Duplicated rollouts")
    with get_context("spawn").Pool(min(3, len(a.jobs))) as pool:
        rows = pool.map(process, a.jobs, chunksize=1)
    (ROOT / "complete.json").write_text(
        json.dumps(dict(zip(a.jobs, rows, strict=True)))
    )


if __name__ == "__main__":
    main()
