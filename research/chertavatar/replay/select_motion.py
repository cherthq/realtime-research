"""Check head and shoulder continuity on the actual 24 FPS selection."""

import json

import mediapipe as mp
import numpy as np
import score
from inputs import ROOT
from phase1_score import track


def main():
    store = {}
    for r in map(json.loads, (ROOT / "blocks.jsonl").read_text().splitlines()):
        if r["panel"] == "pulse":
            store.setdefault((r["pair"], r["arm"]), {})[r["i"]] = r["digest"]
    assert len(store) == 30
    dest = ROOT / "body.jsonl"
    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh,
        mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=0
        ) as segment,
        dest.open("x") as out,
    ):
        for (key, arm), group in store.items():
            chunks = []
            for i in range(5):
                x = np.load(ROOT / (group[i] + ".npy"), allow_pickle=False)
                assert score.sha(x) == group[i]
                chunks.append(x)
            data = track(np.concatenate(chunks), mesh, segment, 0)
            print(
                json.dumps({"pair": key, "arm": arm, **data}, allow_nan=False),
                file=out,
                flush=True,
            )
            print(key, arm, flush=True)


if __name__ == "__main__":
    main()
