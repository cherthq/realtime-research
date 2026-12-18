"""Exploratory framing check on the same initial and final two seconds."""

import argparse
import json

import numpy as np

from .external import ticks
from .external_read import read
from .intervals import rnd, write
from .landmarks import sample
from .public_frames import extract

# Both feet appear in each of these original illustrations or synthetic portraits.
WIDE = frozenset(("063", "066", "067", "069", "074", "077", "079"))


def ends(item):
    pos = ticks(item)[1]
    pos = pos[pos % 4 == 0]
    a, b = pos[pos < 50], pos[pos >= item["frames"] - 50]
    if len(a) < 10 or len(b) < 10 or a[-1] >= b[0]:
        raise ValueError("Need two separate two-second windows")
    return a, b


def scale(a, b):
    def center(seq):
        vals = [row["size"] for row in seq if row["ok"]]
        return float(np.median(vals)) if len(vals) * 5 >= len(seq) * 4 else None

    before, after = center(a), center(b)
    return dict(
        faces_early=sum(v["ok"] for v in a),
        faces_late=sum(v["ok"] for v in b),
        eye_span_early=rnd(before),
        eye_span_late=rnd(after),
        span_ratio=rnd(after / before if before and after else None),
    )


def measure(arm, src, item, blocks, model, segment, mesh):
    import cv2

    a, b = ends(item)
    rgb = list(extract(src, item, blocks, np.r_[a, b]))
    masks = [segment.process(frame).segmentation_mask for frame in rgb]
    area = np.array([np.mean(m > 0.5) for m in masks])
    # Use all pixels of the same 4:3 image for every frame, even if the face is lost.
    thumb = [
        cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA) for frame in rgb
    ]
    vecs = model(thumb)
    centroid = vecs[: len(a)].mean(axis=0)
    sim = vecs @ (centroid / max(np.linalg.norm(centroid), 1e-12))
    if not (np.isfinite(sim).all() and np.isfinite(area).all()):
        raise ValueError("Missing geometry")
    for orientation in range(2):
        seen = []
        for im in rgb:
            try:
                seen.append(sample(mesh, im, bool(orientation)))
            except cv2.error:
                seen.append({"ok": 0})
        yield dict(
            key=item["key"],
            method=arm,
            full_body=int(item["key"] in WIDE),
            mirror=orientation,
            n_start=len(a),
            n_end=len(b),
            occupancy_early=rnd(np.median(area[: len(a)])),
            occupancy_late=rnd(np.median(area[len(a) :])),
            appearance_to_opening=rnd(np.median(sim[len(a) :])),
            **scale(seen[: len(a)], seen[len(a) :]),
        )


def framing(root, name, method, ids):
    import pandas as pd

    d = root / ("shot" + name)
    sample = pd.read_csv(d / "framing.csv", dtype={"key": str})
    if (
        json.loads((d / "complete.json").read_text()) != dict(jobs=[name], rows=40)
        or len(sample) != 40
        or len(sample.drop_duplicates(["key", "mirror"])) != 40
        or any(
            not sample[sample.mirror == k].set_index("key").index.equals(ids)
            for k in (0, 1)
        )
        or not (sample.method == method).all()
        or not (sample.key.isin(WIDE) == sample.full_body).all()
    ):
        raise ValueError("Framing assignment mismatch")
    sample["area_delta"] = sample.occupancy_late - sample.occupancy_early
    return sample


def main():
    import cv2
    import mediapipe as mp
    from inputs import ROOT
    from phase3.score_features import encoder

    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+")
    args = p.parse_args()
    cv2.setNumThreads(1)
    model = encoder()
    rows = []
    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1, refine_landmarks=True
        ) as mesh,
        mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=0
        ) as segment,
    ):
        for name in args.jobs:
            src = ROOT.parent / name
            method = json.loads((src / "protocol.json").read_text())["method"]
            for _, item, blocks in read(src):
                rows.extend(measure(method, src, item, blocks, model, segment, mesh))
                print(method, item["key"], flush=True)
    if len(rows) != len(args.jobs) * 40:
        raise ValueError("Incomplete public framing panel")
    write(ROOT / "framing.csv", rows)
    (ROOT / "complete.json").write_text(
        json.dumps(dict(jobs=args.jobs, rows=len(rows)))
    )


if __name__ == "__main__":
    main()
