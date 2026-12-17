"""Track all unique 64-frame coded segments in the three-factor intervention."""

import argparse
import json
import os
import sys

import numpy as np

from .attribution import SOURCES, prefix
from .color_watch import read
from .trajectory import roster


def samples(src, idx, who, branch, i, mesh):
    import cv2
    import score

    packages = os.environ.get("CHERT_TORCH_PACKAGES")
    if packages and packages not in sys.path:
        sys.path.append(packages)
    from phase2.codec_probe import decoded
    from phase3.score_wire import encode

    from .pulse_view import observed

    pair = []
    for t in (i, i + 1):
        key = branch & prefix(t)
        raw = np.load(src / f"{who}-{key}-{t}.npy", allow_pickle=False)
        if (
            raw.shape != (32, 384, 512, 3)
            or raw.dtype != np.uint8
            or score.sha(raw) != idx[who, key, t]["sha"]
        ):
            raise ValueError("Different source trajectory")
        pair.append(raw)
    rgb = np.concatenate(pair)
    light = [float(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).mean()) for im in rgb]
    bits = encode(rgb, 22)
    trace, straight = [], []
    for image in decoded(bits):
        for x, values in ((image, trace), (image[:, ::-1], straight)):
            try:
                _, value = observed(mesh, x)
            except ValueError as err:
                if str(err) != "Need a complete paired track":
                    raise
                value = None
            values.append(value)
    if len(trace) != 64:
        raise ValueError("Missing coded images")
    return {"bytes": len(bits), "light": light, "straight": straight, "trace": trace}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("job", choices=SOURCES)
    args = cli.parse_args()

    import mediapipe as mp
    import score
    from inputs import ROOT

    job = args.job
    src = ROOT.parent / job
    keys, n, _ = roster(SOURCES[job])
    index = read(src / "blocks.jsonl", ("portrait", "method", "i"))
    cfg = json.loads((src / "complete.json").read_text())
    if len(index) != cfg["n"] or cfg["n"] != len(keys) * sum(
        1 + prefix(i) for i in range(n)
    ):
        raise ValueError("Missing counterfactuals")
    count = 0
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, refine_landmarks=True
    ) as mesh:
        for who in keys:
            for i in range(0, n, 2):
                for branch in range(prefix(i + 1) + 1):
                    part = samples(src, index, who, branch, i, mesh)
                    score.append(
                        "track.jsonl", {"key": who, "i": i, "branch": branch, **part}
                    )
                    count += 1
            print(who, count, flush=True)
    (ROOT / "complete.json").write_text(json.dumps({"job": job, "rows": count}))


if __name__ == "__main__":
    main()
