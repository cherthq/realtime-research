"""Re-read anonymous controls. Separate actual pixel changes from tracker bias.

Coordinates and crops stay in the private workspace. Repeated mirrored
measurements use the same reference flip and the same generated pixels.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from phase3.attentive import bearing
from phase3.axis_design import CONFIRM


def measure(q, mirrored):
    p = np.asarray(q, dtype=np.float64)
    if p.shape != (478, 2) or not np.isfinite(p).all():
        raise ValueError("Require 478 finite points")

    def dist(a, b):
        return np.linalg.norm(p[a] - p[b])

    lenses = ((33, 133, 468, 159, 145), (362, 263, 473, 386, 374))
    aperture = min(float(dist(d, e) / max(1, dist(a, b))) for a, b, c, d, e in lenses)
    left, right = (bearing(p[a], p[b], p[c]) for a, b, c, d, e in lenses)
    head = bearing(p[33], p[263], p[1])
    if head is None or left is None or right is None:
        return None
    sign = np.asarray([-1 if mirrored else 1, 1])
    eyes = (left + right) * sign / 2
    angle = head * sign
    centers = np.stack(
        [p[[a, b]].mean(0) for a, b, *_ in lenses] + [p[[61, 291]].mean(0)]
    )
    if mirrored:
        centers[:, 0] = 512 - centers[:, 0]
        centers[:2] = centers[[1, 0]]
    return {
        "gap": float(dist(13, 14) / max(1, dist(61, 291))),
        "lid": aperture,
        "eyes": eyes.tolist(),
        "asymmetry": float(np.linalg.norm(left - right)),
        "turn": angle.tolist(),
        "centers": centers.tolist(),
    }


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def extract(mesh, source, dst, name, *, warm=False):
    from phase3.score_rollout import load

    who, _ = CONFIRM[name]
    folder = source / name
    (reference,) = read(folder / "guards.jsonl")
    opening = load(folder, who, reference["initial"])
    ref = opening[-1]
    records = {
        r["i"]: r for r in read(folder / "blocks.jsonl") if r["method"] == "balance"
    }
    if set(records) != set(range(240)) or reference["portrait"] != who:
        raise ValueError("Incomplete source")

    def get(frame, flip):
        image = np.ascontiguousarray(frame[:, ::-1] if flip else frame)
        result = mesh.process(image)
        if not result.multi_face_landmarks:
            return None
        points = result.multi_face_landmarks[0].landmark
        return measure([(v.x * 512, v.y * 384) for v in points], flip)

    def save(stream, i, j, frame):
        label = {
            "i": i,
            "j": j,
            "straight": get(frame, False),
            "mirrored": get(frame, True),
        }
        stream.write(json.dumps(label, allow_nan=False, separators=(",", ":")) + "\n")

    path = dst / f"{name}.jsonl"
    with path.open("x", encoding="utf-8") as stream:
        if warm:
            from PIL import Image

            portrait = (
                Path(__file__).resolve().parents[3]
                / "realtime"
                / "demo-avatars"
                / (who + ".png")
            )
            with Image.open(portrait) as image:
                if image.width * 3 != image.height * 4 or len(opening) != 8:
                    raise ValueError("Unexpected reference geometry")
                save(
                    stream,
                    -2,
                    -1,
                    np.array(
                        image.convert("RGB").resize(
                            (512, 384), Image.Resampling.BICUBIC
                        )
                    ),
                )
            for j, image in enumerate(opening):
                save(stream, -1, j, image)
            return None
        save(stream, -1, -1, ref)
        for i in range(240):
            samples = load(folder, f"{who}-balance-{i}", records[i]["sha"])
            if samples.shape != (8, 384, 512, 3):
                raise ValueError("Expected one frame every 160 ms")
            for j, frame in enumerate(samples):
                save(stream, i, j, frame)
            if (i + 1) % 60 == 0:
                print(name, i + 1, flush=True)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--warm", action="store_true")
    args = p.parse_args()
    import cv2
    import mediapipe as mp
    from inputs import ROOT

    cv2.setNumThreads(1)
    checks = {}
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, refine_landmarks=True
    ) as mesh:
        for name in CONFIRM:
            checks[name] = extract(mesh, ROOT.parent, ROOT, name, warm=args.warm)
            if args.warm:
                checks[name] = hashlib.sha256(
                    (ROOT / (name + ".jsonl")).read_bytes()
                ).hexdigest()
    Path(ROOT / "complete.json").write_text(
        json.dumps(
            {
                "sources": checks,
                "frames": (9 if args.warm else 1921) * len(checks),
                "release": False,
            }
        )
    )


if __name__ == "__main__":
    main()
