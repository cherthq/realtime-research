"""Instrument matched native and split RGB. Private coordinates never leave this job."""

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from .design import DEVELOPMENT, TRANSFER

OLD = {
    "whole4": ("lineage4", "adaptive"),
    "whole2": ("lineage2", "adaptive"),
    "split2": ("rollgate", "fixed"),
    "guard2": ("rollgate", "hold28"),
}


def sample(mesh, x, mirror):
    import cv2

    image = np.ascontiguousarray(x[:, ::-1] if mirror else x)
    face = mesh.process(image).multi_face_landmarks
    if not face:
        return {"ok": 0}
    p = np.asarray([(v.x * x.shape[1], v.y * x.shape[0]) for v in face[0].landmark])

    def d(a, b):
        return np.linalg.norm(p[a] - p[b])

    def scale(a, b, c):
        u, v = p[b] - p[a]
        return (
            np.asarray([[u, v], [-v, u]])
            @ (p[c] - (p[a] + p[b]) / 2)
            / max(1, u * u + v * v)
        )

    def crop(a, b, w, h):
        z = (p[a] + p[b]) / 2
        r = round(d(a, b) * w)
        s = round(d(a, b) * h)
        i, j = map(round, z)
        return image[max(0, j - s) : j + s, max(0, i - r) : i + r]

    left_eye = d(159, 145) / max(d(33, 133), 1)
    r = d(386, 374) / max(d(362, 263), 1)
    bearing = (scale(33, 133, 468) + scale(362, 263, 473)) / 2
    head = scale(33, 263, 1)
    lips = crop(61, 291, 0.48, 0.22)
    eye = crop(33, 263, 0.6, 0.24)
    gray = cv2.cvtColor(lips, cv2.COLOR_RGB2GRAY)
    light = gray.astype(float)
    spread = np.percentile(light, 90) - np.percentile(light, 10)
    white = (light > np.percentile(eye, 90) + 15).mean()
    return {
        "ok": 1,
        "left": r if mirror else left_eye,
        "right": left_eye if mirror else r,
        "gape": d(13, 14) / max(1, d(61, 291)),
        "mouth": d(61, 291) / max(1, d(33, 263)),
        "leftgap": d(82, 87) / max(1, d(61, 291)),
        "rightgap": d(312, 317) / max(1, d(61, 291)),
        "iris": bearing[0] * (-1 if mirror else 1),
        "iris_y": bearing[1],
        "yaw": head[0] * (-1 if mirror else 1),
        "pitch": head[1],
        "lip_white": white,
        "lip_contrast": spread,
        "lip_detail": cv2.Laplacian(gray, cv2.CV_32F).std().item(),
        "eye_light": eye.mean(),
        "cx": x.shape[1] - p[1, 0] if mirror else p[1, 0],
        "cy": p[1, 1],
        "size": d(33, 263),
    }


def run(args):
    import cv2
    import mediapipe
    from inputs import ROOT
    from PIL import Image

    key, arm, mirrored, src, sub, stride = args
    cv2.setNumThreads(1)
    src = Path(src)
    assert (src / "complete.json").exists()
    raw = [json.loads(x) for x in (src / "blocks.jsonl").read_text().splitlines()]
    blocks = {x["i"]: x for x in raw if x["portrait"] == key and x["method"] == sub}
    assert blocks and set(blocks) == set(range(len(blocks)))
    result = []
    with mediapipe.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as mesh:
        photo = (
            Path(__file__).resolve().parents[3]
            / "realtime"
            / "demo-avatars"
            / (key + ".png")
        )
        with Image.open(photo) as photo:
            ref = np.array(
                photo.convert("RGB").resize((512, 384), Image.Resampling.BICUBIC)
            )
        result.append(dict(t=-1, **sample(mesh, ref, mirrored)))
        for i in range(len(blocks)):
            y = np.load(src / f"{key}-{sub}-{i}.npy", allow_pickle=False)
            assert hashlib.sha256(y.tobytes()).hexdigest() == blocks[i]["sha"]
            assert y.shape == (32, 384, 512, 3) and y.dtype == np.uint8
            for j in range(0, 32, stride):
                t = 32 * i + j
                result.append(dict(t=t, **sample(mesh, y[j], mirrored)))
    fields = sorted(set().union(*(set(v) for v in result)))
    with (ROOT / f"{key}-{arm}-{int(mirrored)}.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result)
    print(key, arm, mirrored, len(result), sum(v["ok"] for v in result), flush=True)
    return len(result)


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processes", type=int, default=4)
    p.add_argument("--stride", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--arms", nargs="+", default=list(OLD))
    p.add_argument("--portraits", nargs="+", default=list(DEVELOPMENT + TRANSFER))
    p.add_argument("--mirror", action="store_true")
    a = p.parse_args()
    jobs = []
    for key in a.portraits:
        for name in a.arms:
            if name in OLD:
                job, method = OLD[name]
                root = Path(os.environ["CHERT_PREV"])
            else:
                name, job, method = name.split(":")
                root = ROOT.parent
            for mirror in [False, True] if a.mirror else [False]:
                jobs.append((key, name, mirror, root / job, method, a.stride))
    with mp.get_context("spawn").Pool(a.processes) as pool:
        count = sum(pool.imap_unordered(run, jobs))
    (ROOT / "complete.json").write_text(json.dumps(dict(**vars(a), count=count)))


if __name__ == "__main__":
    main()
