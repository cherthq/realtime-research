"""Known synthetic exposure changes on archived crops. No new generation."""

import json
import sys

import cv2
import mediapipe as mp
import numpy as np
import score
from auto_display import Stabilizer
from inputs import ROOT
from phase1_score import track


def challenge(src):
    records = [json.loads(l) for l in (src / "clips.jsonl").read_text().splitlines()]
    index = {"seed": 8, "portrait": 8, "stress": 16}
    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh,
        mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=0
        ) as segment,
    ):
        count = 0
        for r in records:
            if (
                r["method"] not in ("joint", "bounded")
                or r["shift"] % index[r["panel"]]
            ):
                continue
            frames = np.load(src / (r["digest"] + ".npy"), allow_pickle=False)
            assert score.sha(frames) == r["digest"]
            keep = np.flatnonzero(
                (89 + r["offset"] + np.arange(len(frames))) % 25 != 24
            )
            # Fixed synthetic drop after tick 4. No access to reference timing.
            dim = frames.copy()
            dim[5:] = cv2.subtract(
                dim[5:].reshape(-1, 512, 3), (15, 15, 15, 0)
            ).reshape(dim[5:].shape)
            restored = dim.copy()
            fn = Stabilizer(smooth=True)
            last = -1
            for t in keep:
                restored[t] = fn(dim[t], (int(t) - last) / 25)
                last = t
            for mode, y in [("dim", dim), ("restored", restored)]:
                metric = track(y, mesh, segment, r["offset"])
                result = {
                    "key": r["key"],
                    "portrait": r["portrait"],
                    "panel": r["panel"],
                    "method": r["method"],
                    "shift": r["shift"],
                    "mode": mode,
                    "seed": r["seed"],
                    "source_digest": r["digest"],
                    "mae": float(
                        cv2.absdiff(
                            y[keep].reshape(-1, 512, 3),
                            frames[keep].reshape(-1, 512, 3),
                        ).mean()
                    ),
                    **metric,
                }
                score.append("tracks.jsonl", result)
            count += 1
            print(count, flush=True)
    assert count == 56, count
    (ROOT / "complete.json").write_text(json.dumps({"pairs": count, "synthetic": True}))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    challenge(ROOT.parent / sys.argv[1])
