"""Track registered upper-face frequency bands on sampled frames.

Absolute energy varies with content. Keep the initial comparison, temporal
index and repeated-audio design so that stillness is not mistaken for clarity.
"""

import argparse
import json
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def masks():
    y, x = np.ogrid[:64, :96]
    r = np.hypot(y / 64.0, x / 96.0)
    return {
        "low": (r > 0) & (r <= 0.0625),
        "middle": (r > 0.0625) & (r <= 0.25),
        "high": r > 0.25,
    }


def spectrum(face):
    import cv2

    if face.shape != (98, 112):
        raise ValueError("Expected the registered face")
    return cv2.dct(np.ascontiguousarray(face[8:72, 8:104], dtype=np.float32))


def numbers(y, q):
    diff = y.astype(np.float64) - q
    sq = (y.astype(np.float64)) ** 2
    ans = {"mean": float(diff[0, 0] / np.sqrt(diff.size))}
    for name, area in masks().items():
        ans[name] = float(np.sqrt(sq[area].sum() / sq.size))
        ans[name + "_err"] = float(np.sqrt((diff[area] ** 2).sum() / sq.size))
    return ans


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", help="An additional controlled rollout")
    args = p.parse_args()
    import mediapipe as mp
    import score
    from inputs import ROOT
    from phase1_scale_score import align

    from phase3.score_rollout import load

    count = 0
    jobs = [
        ("longface", ("balance",)),
        ("marathon", ("balance",)),
        ("steady", ("balance", "joint")),
        ("steady2", ("balance", "joint")),
    ]
    if args.check:
        if args.check not in ("spectrum", "broad", "narrow"):
            p.error("Unsupported registered panel")
        jobs = [(args.check, None)]
    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh,
        (ROOT / "bands.jsonl").open("x") as dst,
    ):

        def measured(im):
            _, face, _ = align(mesh, im)
            if face is None:
                raise ValueError("Missing appearance anchor or measurement")
            return spectrum(face)

        for name, arms in jobs:
            src = ROOT.parent / name
            protocol = json.loads((src / "protocol.json").read_text())
            n = protocol["blocks"]
            entries = score.rows(src / "blocks.jsonl")
            if len(entries) != json.loads((src / "complete.json").read_text())["n"]:
                raise ValueError("Partial observation")
            sources = {(r["portrait"], r["method"], r["i"]): r["sha"] for r in entries}
            for guard in score.rows(src / "guards.jsonl"):
                who = guard["portrait"]
                initial = load(src, who, guard["initial"])[-1]
                ref = measured(initial)
                for arm in arms or protocol["arms"]:
                    # At most 48 blocks. The repeated 5-block recording
                    # matches the first and last 15 on the same audio phase.
                    ids = (
                        range(n)
                        if n <= 48
                        else [
                            j
                            for z in (0, (n - 15) // 2 // 5 * 5, n - 15)
                            for j in range(z, z + 15)
                        ]
                    )
                    for i in ids:
                        frames = load(src, f"{who}-{arm}-{i}", sources[who, arm, i])
                        for j in (1, 5):
                            row = {
                                "job": name,
                                "key": who,
                                "method": arm,
                                "block": i,
                                "section": min(2, 3 * i // n),
                                "j": j,
                                **numbers(measured(frames[j]), ref),
                            }
                            print(json.dumps(row, allow_nan=False), file=dst)
                            count += 1
                    print(name, who, arm, count, flush=True)
    (ROOT / "complete.json").write_text(json.dumps({"rows": count}))


if __name__ == "__main__":
    main()
