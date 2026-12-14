"""Score only complete, signed-by-digest blocks. Same sampling and ROIs as Phase 1."""

import json
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
import score
from inputs import ROOT
from phase1_scale_score import measure


def samples(src, n, arm):
    rows = {}
    offset = 0
    for i in range(n):
        while i not in rows:
            with (src / "blocks.jsonl").open() as f:
                f.seek(offset)
                for line in f:
                    if not line.endswith("\n"):
                        break
                    offset += len(line)
                    r = json.loads(line)
                    if r["arm"] == arm:
                        assert r["i"] not in rows and r["passes"] == 1
                        rows[r["i"]] = r
            if i not in rows:
                exit_file = src.parent.parent / "auto14" / (src.name + ".exit")
                if exit_file.exists() and exit_file.read_text().strip() != "0":
                    raise RuntimeError("Incomplete render")
                time.sleep(2)
        rgb = np.load(src / f"{arm}-{i}.npy", allow_pickle=False)
        assert len(rgb) == 8 and score.sha(rgb) == rows[i]["sha"]
        yield rgb


if __name__ == "__main__":
    src = ROOT.parent / sys.argv[1]
    arm = sys.argv[2]
    meta = json.loads((src / "protocol.json").read_text())
    assert arm in meta["arms"] and meta["n"] == 480
    cv2.setNumThreads(1)
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, refine_landmarks=True
    ) as mesh:
        measure(mesh, samples(src, 480, arm))
    assert len((ROOT / "tracks.jsonl").read_text().splitlines()) == 3840
    (ROOT / "complete.json").write_text(
        json.dumps({"arm": arm, "n": 480, "seed": meta["seed"]})
    )
