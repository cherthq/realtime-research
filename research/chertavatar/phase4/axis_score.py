"""Extract per-tick translations from measured head flow, before subsampling."""

import argparse
import json

import mediapipe as mp
import numpy as np
import score
from inputs import ROOT


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    count = 0
    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh,
        mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0) as seg,
    ):
        for job in ("cutpath", "cutlate"):
            src = ROOT.parent / job
            series = score.rows(src / "trials.jsonl")
            if (
                len(series) != 32
                or json.loads((src / "complete.json").read_text())["rows"] != 32
            ):
                raise ValueError("Incomplete cuts")
            for r in series:
                for m in r["methods"]:
                    if m["method"] not in ("repair", "original", "lipPath"):
                        continue
                    pictures = np.load(src / (m["raw"] + ".npy"), allow_pickle=False)
                    if score.sha(pictures) != m["raw"]:
                        raise ValueError("Mismatched render")
                    # 89 + 11 is 100, so the scoring skip falls at 24.
                    # Retain all 23 ticks needed for the analytic check.
                    d = score.measure(pictures[:23], mesh, seg, 11)
                    if [t for t, *_ in d] != list(range(23)):
                        raise ValueError("Incomplete support")
                    for t, face, flow in d[6:]:
                        if not face or not flow[2]:
                            raise ValueError(f"Missing face or head flow at {t}")
                        score.append(
                            "flow.jsonl",
                            {
                                "job": job,
                                "key": r["key"],
                                "index": r["index"],
                                "phase": r["phase"],
                                "method": m["method"],
                                "tick": t,
                                "dx": flow[2][0],
                                "dy": flow[2][1],
                                "points": flow[2][-1],
                            },
                        )
                        count += 1
            print(job, count, flush=True)
    (ROOT / "complete.json").write_text(json.dumps({"rows": count}))


if __name__ == "__main__":
    main()
