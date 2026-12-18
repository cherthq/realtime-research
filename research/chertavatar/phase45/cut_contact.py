"""Compact contact sheets for a fixed sample of the interrupted speech trials."""

import argparse
import hashlib
import json

import numpy as np

from .design import TRANSFER
from .unheard_read import groups, frames


def sample_keys():
    for i, person in enumerate(TRANSFER):
        yield f"{person}-{i % 4}-{i // 4}"


def rect(arrays):
    import mediapipe

    keys = []
    with mediapipe.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=True
    ) as mesh:
        for x in arrays:
            for frame in x[::5]:
                seen = mesh.process(frame).multi_face_landmarks
                if seen:
                    p = seen[0].landmark
                    keys.append(((p[13].x + p[14].x) * 256, (p[13].y + p[14].y) * 192))
    if len(keys) < 8:
        raise ValueError("Cannot locate a stable close-up")
    cx, cy = np.rint(np.median(keys, axis=0)).astype(int)
    return [int(np.clip(cx - 78, 0, 356)), int(np.clip(cy - 40, 0, 304)), 156, 80]


def run():
    from inputs import ROOT
    from PIL import Image

    p = argparse.ArgumentParser()
    p.add_argument("source")
    arg = p.parse_args()
    folder = ROOT.parent / arg.source
    groups_by_name = dict(groups(folder))
    result = []
    for name in sample_keys():
        trial = groups_by_name[name]
        old, new, target = (
            frames(folder, trial[k])
            for k in (("full", 0), ("recode", 305), ("heard", 305))
        )
        if not np.array_equal(old[:16], new[:16]):
            raise ValueError("Different history")
        files = []
        for i, arr in enumerate(
            (old[:16], old[16:], new[16:], target[:16], target[16:])
        ):
            tile = (
                arr.reshape(4, 4, 384, 512, 3)
                .transpose(0, 2, 1, 3, 4)
                .reshape(1536, 2048, 3)
            )
            path = ROOT / f"{name}-{i}.webp"
            Image.fromarray(tile).save(path, quality=94, method=4)
            files.append(
                dict(name=path.name, sha=hashlib.sha256(path.read_bytes()).hexdigest())
            )
        result.append(dict(name=name, rect=rect([old, new, target]), files=files))
    (ROOT / "complete.json").write_text(
        json.dumps(dict(source=arg.source, panels=result))
    )


if __name__ == "__main__":
    run()
