"""Score every output at 25 Hz in both orientations. Images stay private."""

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from .follow_mouth import PEOPLE, SEEDS
from .landmarks import sample


def handle(job):
    import cv2
    import mediapipe
    from inputs import ROOT

    folder, row = job
    frames = np.load(folder / (row["name"] + ".npy"), allow_pickle=False)
    if (
        frames.shape != (96, 384, 512, 3)
        or hashlib.sha256(frames.tobytes()).hexdigest() != row["sha"]
    ):
        raise ValueError("Wrong clip")
    cv2.setNumThreads(1)
    data = []
    with mediapipe.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as mesh:
        for flip in (0, 1):
            for i, frame in enumerate(frames):
                rec = sample(mesh, frame, flip)
                data.append(dict(name=row["name"], i=i, flip=flip, **rec))
    if any(x["ok"] for x in data[:96]):
        # Single stable crop so that head motion remains visible inside each strip.
        valid = [x for x in data[:96] if x["ok"]]
        x, y = (round(np.median([q[k] for q in valid])) for k in ("cx", "cy"))
        x, y = int(np.clip(x, 112, 400)), int(np.clip(y, 96, 288))
        strip = np.concatenate(
            [
                frames[t, y - 96 : y + 96, x - 112 : x + 112]
                for t in (2, 10, 18, 26, 31, 34, 38, 44, 50, 60)
            ],
            axis=1,
        )
        if not cv2.imwrite(
            str(ROOT / (row["name"] + ".jpg")),
            strip[:, :, ::-1],
            [cv2.IMWRITE_JPEG_QUALITY, 88],
        ):
            raise ValueError("Failed to write strip")
    return data


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--processes", type=int, default=5)
    a = p.parse_args()
    path = ROOT.parent / a.source
    n = json.loads((path / "complete.json").read_text())["clips"]
    rows = [json.loads(r) for r in (path / "clips.jsonl").read_text().splitlines()]
    expected = {
        (k, s, h, z)
        for k in PEOPLE
        for s in SEEDS
        for h in range(2 if n == 64 else 1)
        for z in range(2 if n == 64 else 1)
    }
    if n == 64 and all(row["arm"] == "cross" for row in rows):
        expected = {(k, s, h, 0) for k in PEOPLE for s in SEEDS for h in SEEDS}
    fields = ("portrait", "seed", "past", "future")
    if n == 256 and all(row["arm"] == "factor" for row in rows):
        expected = {
            (k, s, h, 0, z) for k in PEOPLE for s in SEEDS for h in SEEDS for z in SEEDS
        }
        fields += ("anchor",)
    if (
        n not in (16, 64, 256)
        or len(rows) != n
        or {tuple(row[k] for k in fields) for row in rows} != expected
    ):
        raise ValueError("Unmatched cohort")
    with mp.get_context("spawn").Pool(a.processes) as pool:
        results = list(pool.imap(handle, [(path, r) for r in rows]))
    data = [r for rows in results for r in rows]
    with (ROOT / "tracks.csv").open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=sorted({k for r in data for k in r}))
        writer.writeheader()
        writer.writerows(data)
    (ROOT / "complete.json").write_text(
        json.dumps({"clips": n, "ticks": len(data), "ok": sum(r["ok"] for r in data)})
    )


if __name__ == "__main__":
    main()
