"""Offline setup. Estimate a single coarse region on each input still."""

import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from inputs import ROOT, digest


def region(image, mesh, lips=False):
    result = mesh.process(image)
    if not result.multi_face_landmarks or len(result.multi_face_landmarks) != 1:
        return None
    landmarks = result.multi_face_landmarks[0].landmark
    pair = (61, 291) if lips else (33, 263)
    a, b = np.array([(landmarks[i].x * 512, landmarks[i].y * 384) for i in pair])
    return np.rint([*((a + b) * 0.5), np.linalg.norm(a - b)]).astype(int).tolist()


def trajectory():
    """Evaluate the fixed stencil offline. No landmark track leaves the scorer."""
    import score

    from .score_rollout import load

    stills = ROOT.parent / "lipsroi"
    coords = json.loads((stills / "regions.json").read_text())
    if not json.loads((stills / "complete.json").read_text())["lips"]:
        raise ValueError("Wrong region")
    count = 0
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=2, refine_landmarks=True
    ) as mesh:
        for job in ("longface", "marathon"):
            src = ROOT.parent / job
            meta = json.loads((src / "protocol.json").read_text())
            (who,) = meta["portraits"]
            records = score.rows(src / "blocks.jsonl")
            if len(records) != json.loads((src / "complete.json").read_text())["n"]:
                raise ValueError("Incomplete source")
            samples = {r["i"]: r for r in records if r["method"] == "balance"}
            if len(samples) != meta["blocks"]:
                raise ValueError("Missing baseline block")
            path = (
                Path(__file__).resolve().parents[3]
                / "realtime"
                / "demo-avatars"
                / (who + ".png")
            )
            if coords[who]["sha"] != digest(path):
                raise ValueError("Changed portrait")
            origin = np.asarray(coords[who]["region"])
            positions = []
            for i in range(76, 124):
                block = samples[i]
                if block["silence"] != (80 <= i < 120):
                    raise ValueError("Unexpected interval")
                frames = load(src, f"{who}-balance-{i}", block["sha"])
                for rgb in frames:
                    obs = region(rgb, mesh, lips=True)
                    if obs is None:
                        raise ValueError("Missing face")
                    positions.append(obs)
            data = np.array(positions)
            # The last saved sample of the 3rd quiet block is a sparse
            # scoring proxy. The renderer instead uses tick 31 directly.
            for start, stop, name in [
                (4, 7, "start"),
                (7, 18, "early"),
                (18, 44, "late"),
                (44, 48, "restart"),
            ]:
                q = data[8 * start : 8 * stop]
                for marker, base in [("still", origin), ("recent", data[8 * 7 - 1])]:
                    if name == "start" and marker == "recent":
                        continue
                    d = q[:, :2] - base[:2]
                    outside = (
                        np.linalg.norm(d / (np.array([0.84, 0.46]) * base[2]), axis=1)
                        >= 1
                    )
                    distance = np.linalg.norm(d, axis=1)
                    cell = np.max(np.abs(q[:, :2] // 32 - base[:2] // 32), axis=1)
                    score.append(
                        "layout.jsonl",
                        {
                            "key": who,
                            "panel": name,
                            "anchor": marker,
                            "n": len(q),
                            "dx": float(np.mean(d[:, 0])),
                            "dy": float(np.mean(d[:, 1])),
                            "median": float(np.median(distance)),
                            "p95": float(np.quantile(distance, 0.95)),
                            "outside": int(outside.sum()),
                            "outside_grid": int((cell > 1).sum()),
                        },
                    )
                    count += 1
    (ROOT / "complete.json").write_text(json.dumps({"panels": count}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lips", action="store_true")
    parser.add_argument("--trajectory", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.trajectory:
        return trajectory()
    folder = Path(__file__).resolve().parents[3] / "realtime" / "demo-avatars"
    coords = {}
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=2, refine_landmarks=False
    ) as mesh:
        for path in sorted(folder.glob("call[0-9][0-9].png")):
            x = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            if x.shape != (480, 640, 3):
                raise ValueError("Only the standard 4:3 demo assets are calibrated")
            coords[path.stem] = {
                "sha": digest(path),
                "region": region(x, mesh, lips=args.lips),
            }
    (ROOT / "regions.json").write_text(json.dumps(coords))
    (ROOT / "complete.json").write_text(
        json.dumps({"images": len(coords), "lips": args.lips})
    )


if __name__ == "__main__":
    main()
