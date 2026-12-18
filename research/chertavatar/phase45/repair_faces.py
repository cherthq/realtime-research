"""Read once while trial RGB is private and short lived."""

import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from .intervals import write
from .landmarks import sample


def group(args):
    import cv2
    import mediapipe

    path, subset = args
    cv2.setNumThreads(1)
    result = []
    with mediapipe.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as mesh:
        for d in subset:
            name = d["file"]
            if name != Path(name).name:
                raise ValueError("Expected a local file")
            x = np.load(path / name, allow_pickle=False)
            if (
                x.shape != (17, 384, 512, 3)
                or x.dtype != np.uint8
                or hashlib.sha256(x.tobytes()).hexdigest() != d["sha"]
                or hashlib.sha256(x[1:].tobytes()).hexdigest() != d["new"]
            ):
                raise ValueError("Unverified trial")
            for mirror in (0, 1):
                for i, frame in enumerate(x):
                    t = sample(mesh, frame, mirror)
                    result.append(
                        dict(
                            file=name,
                            tick=i - 1,
                            mirror=mirror,
                            **{
                                k: t.get(k, np.nan)
                                for k in ("gape", "cx", "cy", "size")
                            },
                        )
                    )
    return result


def main():
    from inputs import ROOT

    records = json.loads((ROOT.parent / "batch.json").read_text())
    with mp.get_context("spawn").Pool(5) as pool:
        parts = pool.map(group, [(ROOT.parent, records[i::5]) for i in range(5)])
    rows = [row for part in parts for row in part]
    if len(rows) != len(records) * 34 or len({r["file"] for r in rows}) != len(records):
        raise ValueError("Missing recording")
    write(ROOT / "tracks.csv", rows)
    (ROOT / "complete.json").write_text(json.dumps(dict(count=len(records))))


if __name__ == "__main__":
    main()
