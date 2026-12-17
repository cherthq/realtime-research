"""Compare short and long shoulder translations on the same displayed endpoints."""

import argparse
import itertools
import json

import numpy as np

from .torso import GAMMA, GRID, LUT, drift, verify

ARMS = {
    "adaptive4": ("lineage4", "adaptive"),
    "adaptive2": ("lineage2", "adaptive"),
    "fixed": ("rollgate", "fixed"),
    "hold28": ("rollgate", "hold28"),
}
FRAMES = 24 * 32
PEOPLE = tuple(f"call{i:02}" for i in range(1, 11))


def intervals(n=FRAMES):
    """The near endpoint is always the next displayed image, even on a cap skip."""
    ticks = [t for t in range(n) if (89 + t) % 25 != 24]
    visible = set(ticks)
    for i, (a, b) in enumerate(itertools.pairwise(ticks)):
        yield i, a, b, 1
        end = a + 8 if a + 8 in visible else a + 9
        if end < n:
            yield i, a, end, 8


def calibration():
    import cv2

    pair = verify()
    rng = np.random.default_rng(306287)
    yy, xx = np.mgrid[28:344:GRID, 28:482:GRID]
    lab = np.select([xx < 135, xx > 368, (xx > 213) & (xx < 282)], [1, 2, 4], 0)
    a = rng.integers(2, 43, size=(384, 512), dtype=np.uint8)
    a = LUT[cv2.GaussianBlur(a, (5, 5), 1.2)]
    b = np.roll(a, (3, 4), axis=(0, 1))
    b[:, 169:325] = a[:, 169:325]
    move = drift(a, b, (xx, yy, lab), 8)[-1]
    still = drift(a, a.copy(), (xx, yy, lab), 8)[-1]
    if move is None or abs(move - 0.625) > 0.02 or still is None or still > 1e-4:
        raise ValueError("Unexpected motion for known dark texture")
    return [*pair, move, still]


def path(source, mesh, segment):
    import cv2
    import score

    gray = {}
    zone = None
    current = None
    result = []
    for i, a, b, lag in intervals():
        if current != a:
            current = a
            gray = {j: frame for j, frame in gray.items() if j >= a}
            if i % 4 == 0:
                face = score.sample(source[a], mesh)
                zone = score.zone(source[a], face, segment, step=GRID) if face else None
        for t in (a, b):
            if t not in gray:
                gray[t] = cv2.LUT(cv2.cvtColor(source[t], cv2.COLOR_RGB2GRAY), LUT)
        value, count = None, 0
        if zone is not None:
            _, _, sizes, value = drift(gray[a], gray[b], zone, b - a)
            count = min(sizes)
        result.append([a, b, lag, count, value])
    return result


def load(src, who, method, *, blocks=24):
    import score

    index = {
        x["i"]: x["sha"]
        for x in score.rows(src / "blocks.jsonl")
        if x["portrait"] == who and x["method"] == method
    }
    if blocks < 1 or set(index) != set(range(blocks)):
        raise ValueError("Incomplete rollout")
    movie = np.empty((blocks * 32, 384, 512, 3), np.uint8)
    for i, digest in index.items():
        x = np.load(src / f"{who}-{method}-{i}.npy", allow_pickle=False)
        if x.shape != movie[:32].shape or x.dtype != np.uint8 or score.sha(x) != digest:
            raise ValueError("Geometry, storage or clip hash changed")
        movie[32 * i : 32 * (i + 1)] = x
    return movie


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    check = calibration()
    if args.check:
        print(check)
        return
    import mediapipe as mp
    import score
    from inputs import ROOT

    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh,
        mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=0
        ) as segment,
    ):
        for who in PEOPLE:
            for label, (job, method) in ARMS.items():
                track = path(load(ROOT.parent / job, who, method), mesh, segment)
                score.append(
                    "movement.jsonl", {"key": who, "method": label, "samples": track}
                )
                print(who, label, len(track), flush=True)
    (ROOT / "complete.json").write_text(
        json.dumps(
            {
                "rows": len(PEOPLE) * len(ARMS),
                "gamma": GAMMA,
                "grid": GRID,
                "synthetic": check,
            }
        )
    )


if __name__ == "__main__":
    main()
