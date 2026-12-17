"""Second shoulder measurement on unchanged clips. No images are written."""

import argparse
import json

import numpy as np

GAMMA = 0.55
GRID = 4
LUT = np.rint(255 * (np.arange(256) / 255) ** GAMMA).astype(np.uint8)


def drift(a, b, zone, step, *, vectors=None):
    import cv2
    import score

    xx, yy, lab = zone
    bright = cv2.cornerMinEigenVal(a, 3)[yy, xx]
    good = np.isin(lab, (1, 2, 4)) & (bright > 1.0e-5)
    ids = lab[good]
    raw = [int((lab == i).sum()) for i in (1, 2, 4)]
    support = [int((ids == i).sum()) for i in (1, 2, 4)]
    if not good.any():
        return raw, support, [0, 0, 0], None
    pts = np.stack([xx[good], yy[good]], 1).astype("f")
    valid, delta = score.flow(a, b, pts)
    bins = [delta[(ids == k) & valid] for k in (1, 2, 4)]
    n = list(map(len, bins))
    speed = None
    if min(n) >= 6:
        left, right, bg = [np.median(x, axis=0) for x in bins]
        speed = float(np.linalg.norm(0.5 * (left + right) - bg) / step)
        if vectors is not None:
            vectors.extend((left / step, right / step, bg / step))
    return raw, support, n, speed


def verify():
    import cv2

    rng = np.random.default_rng(873)
    yy, xx = np.mgrid[22:358:GRID, 22:488:GRID]
    label = np.select(
        [xx < 142, (xx > 350) & (xx < 476), (xx > 176) & (xx < 310)], [1, 2, 4], 0
    )
    band = (xx, yy, label)
    texture = rng.integers(2, 35, (384, 512), dtype=np.uint8)
    still = LUT[cv2.GaussianBlur(texture, (3, 3), 0)]
    moved = np.roll(still, 2, axis=1)
    moved[:, 157:330] = still[:, 157:330]
    dx = drift(still, moved, band, 1)[-1]
    dt = drift(still, moved, band, 2)[-1]
    no_signal = drift(still * 0, still * 0, band, 1)[-1]
    if (
        dx is None
        or dt is None
        or abs(dx - 2) > 0.05
        or abs(dt - 1) > 0.025
        or no_signal is not None
    ):
        raise ValueError("Unreliable synthetic translation or blank texture")
    return [dx, dt]


def measure(x, mesh, segment, offset):
    import cv2
    import score

    res = []
    last = prev = zone = None
    position = 0
    for tick, im in enumerate(x):
        if (89 + offset + tick) % 25 == 24:
            continue
        gray = cv2.LUT(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), LUT)
        if prev is not None:
            res.append([tick, *drift(prev, gray, zone, tick - position)])
        if len(res) % 4 == 0:
            last = score.sample(im, mesh) or last
            if last is None:
                raise ValueError("Face missing at initialization")
            zone = score.zone(im, last, segment, step=GRID)
        prev = gray
        position = tick
    return res


def main():
    parser = argparse.ArgumentParser()
    from .crossed import DESIGNS as SCHEDULE

    parser.add_argument(
        "job", choices=["portraitgate", "portraitshift", "verify", *SCHEDULE]
    )
    job = parser.parse_args().job
    check = verify()
    if job == "verify":
        print(check)
        return
    import mediapipe as mp
    import score
    from inputs import ROOT

    src = ROOT.parent / job
    rows = score.rows(src / "clips.jsonl")
    expected = 40 * len(SCHEDULE[job][2]) if job in SCHEDULE else 160
    if len(rows) != expected or json.loads((src / "complete.json").read_text())[
        "clips"
    ] != len(rows):
        raise ValueError("Incomplete roster")
    cache = {}
    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh,
        mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=0
        ) as segment,
    ):
        for i, r in enumerate(rows, 1):
            key = (r["digest"], r["offset"])
            if key not in cache:
                x = np.load(src / (key[0] + ".npy"), mmap_mode="r", allow_pickle=False)
                if score.sha(x) != key[0] or x.shape[1:] != (384, 512, 3):
                    raise ValueError("Wrong file or raster")
                cache[key] = measure(x, mesh, segment, key[1])
            entry = {k: r[k] for k in ("key", "shift", "method", "digest")}
            score.append("shoulder.jsonl", dict(**entry, steps=cache[key]))
            if i % 10 == 0:
                print(i, flush=True)
    (ROOT / "complete.json").write_text(
        json.dumps(
            {
                "rows": len(rows),
                "source": job,
                "gamma": GAMMA,
                "grid": GRID,
                "synthetic": check,
            }
        )
    )


if __name__ == "__main__":
    main()
