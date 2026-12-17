"""Measure capped motion and full-rate mouth landmarks from completed or ongoing replays."""

import json
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
import score
from inputs import ASSETS, ROOT, cases


class Eyes:
    def __init__(self, mesh):
        self.mesh = mesh
        self.values = []

    def process(self, frame):
        result = self.mesh.process(frame)
        iris = None
        if result.multi_face_landmarks:
            p = np.array(
                [
                    (v.x * 512, v.y * 384)
                    for v in result.multi_face_landmarks[0].landmark
                ]
            )

            def normalized(a, b, c):
                u = p[b] - p[a]
                return (
                    (p[c] - (p[a] + p[b]) / 2) @ np.array([u, [-u[1], u[0]]]).T
                ) / max(u @ u, 1)

            iris = ((normalized(33, 133, 468) + normalized(362, 263, 473)) / 2).tolist()
        self.values.append(iris)
        return result


def track(arr, mesh, segment, offset):
    eyes = Eyes(mesh)
    capped = score.measure(arr, eyes, segment, offset)
    gaps = [None] * len(arr)
    motion = []
    for (t, face, flow), iris in zip(capped, eyes.values, strict=True):
        if face:
            gaps[t] = face[4]
        motion.append(
            [t, face[5] if face else None, iris, [v[:2] if v else None for v in flow]]
        )
    for t, im in enumerate(arr):
        if (89 + offset + t) % 25 == 24:
            gaps[t] = score.mouth_ratio(mesh, im)
    return {"gaps": gaps, "motion": motion}


def reference(row, mesh):
    cap = cv2.VideoCapture(str(ASSETS / "continuous" / row["source"] / "reference.mp4"))
    try:
        assert abs(cap.get(cv2.CAP_PROP_FPS) - 25) < 0.01
        return [
            score.mouth_ratio(mesh, cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2RGB))
            for _ in range(100)
        ]
    finally:
        cap.release()


def main(src, *, common_grid=False, paper_grid=False):
    if paper_grid and not common_grid:
        raise ValueError("Expected aspect-preserving common grid")
    done = 0
    cache = {}
    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh,
        mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=0
        ) as segment,
    ):
        refs = {r["key"]: reference(r, mesh) for r in cases()[::2]}
        while True:
            complete = (src / "complete.json").exists()
            log = src / "clips.jsonl"
            if log.exists():
                for line in log.read_text().splitlines(keepends=True)[done:]:
                    if not line.endswith("\n"):
                        break
                    row = json.loads(line)
                    h = row["digest"]
                    key = (h, row["offset"])
                    if key not in cache:
                        arr = np.load(
                            src / (h + ".npy"), mmap_mode="r", allow_pickle=False
                        )
                        assert score.sha(arr) == h
                        if paper_grid:
                            if arr.shape[1:] != (512, 768, 3):
                                raise ValueError("Wrong shape for the paper comparison")
                            # Fit the image to the existing 4:3 tracker without
                            # stretching the face or cropping either shoulder.
                            arr = np.pad(
                                arr,
                                ((0, 0), (32, 32), (0, 0), (0, 0)),
                                constant_values=112,
                            )
                        if common_grid and arr.shape[1:] != (384, 512, 3):
                            if arr.shape[1:] not in ((480, 640, 3), (576, 768, 3)):
                                raise ValueError("Unexpected picture dimensions")
                            arr = np.stack(
                                [
                                    cv2.resize(
                                        f, (512, 384), interpolation=cv2.INTER_AREA
                                    )
                                    for f in arr
                                ]
                            )
                        cache[key] = track(arr, mesh, segment, row["offset"])
                    ref = next(
                        v
                        for k, v in refs.items()
                        if k.split("-")[1] == row["key"].split("-")[1]
                    )
                    score.append(
                        "metrics.jsonl", dict(**row, reference=ref, **cache[key])
                    )
                    done += 1
                    if done % 10 == 0:
                        print(done, flush=True)
            if complete:
                assert done and done == len(score.rows(log))
                report = {"clips": done}
                if paper_grid:
                    report["pad_rows"] = 32
                if common_grid:
                    report["common_grid"] = [512, 384]
                (ROOT / "complete.json").write_text(json.dumps(report))
                return
            if (src.parent.parent / (src.name + ".exit")).exists() and not (
                src / "complete.json"
            ).exists():
                raise RuntimeError("Incomplete GPU run")
            time.sleep(1)


if __name__ == "__main__":
    main(
        ROOT.parent / sys.argv[1],
        common_grid=sys.argv[2:] in (["--common-grid"], ["--paper-grid"]),
        paper_grid=sys.argv[2:] == ["--paper-grid"],
    )
