"""Sparse landmarks plus full cadence luma/seam checks for regenerated silence."""

import json
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
import score
from inputs import ROOT


def analyze(src):
    arms = json.loads((src / "protocol.json").read_text())["arms"]
    prev = {}
    cache = {}
    count = 0
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, refine_landmarks=True
    ) as mesh:
        while count < 120 * len(arms):
            if (src.parent.parent / "auto14" / (src.name + ".exit")).exists() and not (
                src / "complete.json"
            ).exists():
                raise RuntimeError("Incomplete render")
            for line in (
                (src / "blocks.jsonl").read_text().splitlines(keepends=True)[count:]
            ):
                if not line.endswith("\n"):
                    break
                r = json.loads(line)
                who, i, arm, h = (r[k] for k in ("who", "i", "arm", "digest"))
                y = np.load(src / (h + ".npy"), allow_pickle=False)
                assert score.sha(y) == h
                if h not in cache:
                    cache[h] = [score.mouth_ratio(mesh, im) for im in y[::4]]
                diffs = []
                for j, im in enumerate(y):
                    if (89 + 32 * i + j) % 25 == 24:
                        continue
                    prev_key = (who, arm)
                    if prev_key in prev:
                        t, old = prev[prev_key]
                        diffs.append(cv2.absdiff(im, old).mean() / (32 * i + j - t))
                    prev[prev_key] = (32 * i + j, im)
                score.append(
                    "tracks.jsonl",
                    dict(**r, gaps=cache[h], worst=max(diffs), seam=diffs[0]),
                )
                if i in (
                    (234, 235, 237, 240, 252)
                    if who == "call02"
                    else (210, 218, 222, 231, 252)
                ):
                    thumb = cv2.resize(y[16], (288, 216), interpolation=cv2.INTER_AREA)
                    assert cv2.imwrite(
                        str(ROOT / f"{who}-{arm}-{i}.jpg"), thumb[:, :, ::-1]
                    )
                count += 1
                if count % 50 == 0:
                    print(count, flush=True)
            time.sleep(1)
    for who, indices in [
        ("call02", [234, 235, 237, 240, 252]),
        ("call07", [210, 218, 222, 231, 252]),
    ]:
        rows = []
        for arm in arms:
            row = np.hstack(
                [cv2.imread(str(ROOT / f"{who}-{arm}-{i}.jpg")) for i in indices]
            )
            for k, i in enumerate(indices):
                label = f"{arm}    {1.28 * i + 0.64:.2f} s"
                cv2.rectangle(
                    row, (k * 288, 193), ((k + 1) * 288, 216), (26, 20, 18), -1
                )
                cv2.putText(
                    row,
                    label,
                    (k * 288 + 8, 210),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            rows.append(row)
        assert cv2.imwrite(str(ROOT / f"{who}.jpg"), np.vstack(rows))
    (ROOT / "complete.json").write_text(
        json.dumps({"blocks": count, "unique": len(cache)})
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    analyze(ROOT.parent / sys.argv[1])
