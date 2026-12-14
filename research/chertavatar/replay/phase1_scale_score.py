"""Measure drift and short replays at a shared 512 x 384 observation size."""

import json
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
import score
from inputs import ROOT
from phase1_score import cases, reference, track


def resize(im):
    if im.shape[:2] == (384, 512):
        return im
    return cv2.resize(im, (512, 384), interpolation=cv2.INTER_AREA)


def align(mesh, im):
    face = mesh.process(im)
    if not face.multi_face_landmarks:
        return None, None, None
    p = np.array(
        [(v.x * 512, v.y * 384) for v in face.multi_face_landmarks[0].landmark],
        dtype=np.float32,
    )
    gap = np.linalg.norm(p[13] - p[14]) / max(1.0, np.linalg.norm(p[61] - p[291]))
    u = p[[33, 263, 1]]
    mat = cv2.getAffineTransform(
        u, np.array([[24, 31], [88, 31], [56, 69]], np.float32)
    )
    crop = cv2.warpAffine(im, mat, (112, 98), flags=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    edge = float(cv2.Laplacian(gray[8:75, 10:102], cv2.CV_32F).var())
    return float(gap), gray, edge


def measure(mesh, blocks):
    previous = None
    first = None
    for i, frames in enumerate(blocks):
        for j, im in enumerate(frames):
            rgb = resize(im)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            gap, roi, detail = align(mesh, rgb)
            head, torso = score.shift(previous, gray)
            previous = gray
            corr = None
            if roi is not None:
                if first is None:
                    first = roi.copy()
                corr = float(cv2.matchTemplate(roi, first, cv2.TM_CCOEFF_NORMED)[0, 0])
            score.append(
                "tracks.jsonl",
                {
                    "i": i,
                    "j": j,
                    "y": float(gray.mean()),
                    "shirt": rgb[328:365, 305:340].mean((0, 1)).tolist(),
                    "head": head,
                    "torso": torso,
                    "gap": gap,
                    "edge": detail,
                    "corr": corr,
                },
            )
        if i % 80 == 0:
            print("track", i, flush=True)


def samples(src, n):
    for i in range(n):
        if src.name != "two":
            log = src / "blocks.jsonl"
            while True:
                if log.exists():
                    lines = log.read_text().splitlines(keepends=True)
                    idx = i + min(20, i + 1)
                    # Paired arms alternate in the first 20 blocks.
                    if len(lines) > idx and lines[idx].endswith("\n"):
                        break
                if (src.parent.parent / (src.name + ".exit")).exists():
                    raise RuntimeError("Incomplete block log")
                time.sleep(1)
            r = next(
                json.loads(v)
                for v in lines[max(0, idx - 1) : idx + 1]
                if json.loads(v)["key"] == "b" + str(i)
            )
        x = np.load(src / f"b{i}.npy", allow_pickle=False)
        if src.name == "two":
            assert len(x) in (8, 32)
            x = x[:: len(x) // 8]
        assert len(x) == 8
        if src.name != "two":
            assert score.sha(x) == r["sha"]
        yield x


def main(src):
    n = 480 if src.name in ("two", "scale512") else 20
    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh,
        mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=0
        ) as segment,
    ):
        measure(mesh, samples(src, n))
        if src.name != "two":
            while not (src / "complete.json").exists():
                if (src.parent.parent / (src.name + ".exit")).exists():
                    raise RuntimeError("Incomplete short panel")
                time.sleep(1)
            ref = reference(cases()[0], mesh)
            rows = score.rows(src / "clips.jsonl")
            assert len(rows) == 16
            for r in rows:
                arr = np.load(
                    src / (r["digest"] + ".npy"), mmap_mode="r", allow_pickle=False
                )
                assert score.sha(arr) == r["digest"]
                obs = (
                    arr if arr.shape[2] == 512 else np.stack([resize(im) for im in arr])
                )
                score.append(
                    "metrics.jsonl",
                    dict(**r, reference=ref, **track(obs, mesh, segment, r["offset"])),
                )
    (ROOT / "complete.json").write_text(json.dumps({"samples": n * 8}))


if __name__ == "__main__":
    main(ROOT.parent / sys.argv[1])
