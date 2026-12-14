"""Compare matched RGB frames against the same uncued reference regions."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


def array(root, digest):
    a = np.load(root / (digest + ".npy"), mmap_mode="r", allow_pickle=False)
    assert a.shape == (32, 384, 512, 3) and hashlib.sha256(a).hexdigest() == digest
    return a


def regions(mesh, frame, brick):
    out = mesh.process(frame)
    if not out.multi_face_landmarks:
        raise ValueError("Control face missing")
    pts = np.array(
        [
            (round(i.x * 512), round(i.y * 384))
            for i in out.multi_face_landmarks[0].landmark
        ],
        np.int32,
    )
    labels = np.zeros((384, 512), np.uint8)
    cv2.fillConvexPoly(labels, cv2.convexHull(pts), 1)
    size = np.linalg.norm(pts[61] - pts[291])
    center = tuple((pts[13] + pts[14]) // 2)
    cv2.ellipse(
        labels, center, (round(size * 0.75), round(size * 0.48)), 0, 0, 360, 2, -1
    )
    if brick:
        labels[20:135, 390:490] = 3
        labels[328:365, 305:340] = 4
    else:
        labels[55:145, 404:475] = 3
        labels[321:374, 74:116] = 4
    return labels


def score(mesh, root, key, k, group, recovery):
    base = array(root, group["joint"])
    frames = {arm: array(root, v) for arm, v in group.items() if arm != "joint"}
    if k == 1 and recovery is not None:
        assert recovery["original"] == recovery["restored"] == group["joint"]
        assert recovery["bounded"] == group["bounded"]
        frames["denoiser_only"] = array(root, recovery["denoiser_only"])
        frames["decoder_delta"] = frames["bounded"]
    rows = []
    for j, im in enumerate(base):
        label = regions(mesh, im, key.startswith("call07")).ravel()
        counts = np.bincount(label, minlength=5)
        assert counts.min() > 0
        for arm, arr in frames.items():
            ref = im if arm != "decoder_delta" else frames["denoiser_only"][j]
            delta = arr[j].astype(np.int16) - ref
            mae = np.abs(delta).mean(axis=2)
            stats = np.bincount(label, weights=mae.ravel(), minlength=5) / counts
            rows.append(
                {
                    "pair": key,
                    "block": k,
                    "tick": j,
                    "arm": arm,
                    "mae": mae.mean(),
                    "face": stats[1],
                    "mouth": stats[2],
                    "background": stats[3],
                    "shirt": stats[4],
                    "outside": (mae.sum() - counts[2] * stats[2])
                    / (mae.size - counts[2]),
                    "brightness": abs(
                        np.dot(delta.mean(axis=(0, 1)), [0.299, 0.587, 0.114])
                    ),
                }
            )
    return rows


def run(root):
    def read(name):
        return [json.loads(line) for line in (root / name).read_text().splitlines()]

    restore = {r["pair"]: r for r in read("restore.jsonl")}
    blocks = {}
    for r in read("pulses.jsonl"):
        v = blocks.setdefault((r["pair"], r["i"]), {})
        assert r["arm"] not in v
        v[r["arm"]] = r["digest"]
    assert len(restore) == 6 and len(blocks) == 30
    rows = []
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, refine_landmarks=True
    ) as mesh:
        for (key, k), group in blocks.items():
            assert set(group) == {"joint", "bounded", "mouth", "video"}
            rows.extend(score(mesh, root, key, k, group, restore[key]))
    with (root / "regions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
