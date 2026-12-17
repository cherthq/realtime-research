"""Paired measures on the exact same shoulder sites and frames."""

import argparse
import json

import numpy as np

SOURCE = {
    "origin4": ("adaptive",),
    "origin2": ("adaptive",),
    "cuelast": ("joint", "hold28"),
}
SPANS = (1, 8)
REGIONS = (1, 2, 4)
CLIP_TICKS = (66, 79, 91)


def offsets(offset, ticks):
    return [
        i
        for i in range(0, ticks - max(SPANS), 4)
        if all((89 + offset + i + t) % 25 != 24 for t in (0, *SPANS))
    ]


def normalize(gray):
    import cv2

    image = gray.astype(np.float32)
    mean = cv2.blur(image, (19, 19))
    scale = np.sqrt(np.maximum(cv2.blur(image**2, (19, 19)) - mean**2, 0) + 4.0**2)
    return np.rint(128 + 36 * (image - mean) / scale).clip(0, 255).astype(np.uint8)


def shift(gray, dx):
    import cv2

    # Measured on each real scene, including flat clothes and background.
    b = cv2.convertScaleAbs(gray, alpha=1.04, beta=3)
    return cv2.warpAffine(
        b,
        np.float32([[1, 0, dx], [0, 1, 0]]),
        gray.shape[::-1],
        borderMode=cv2.BORDER_REFLECT_101,
    )


def sites(gray, zone):
    import cv2

    x, y, lab = zone
    textured = cv2.cornerMinEigenVal(gray, 3)[y, x] > 1.0e-5
    ok = np.isin(lab, REGIONS) & textured
    return np.stack([x[ok], y[ok]], axis=1).astype("f"), lab[ok]


def both(a, b, pts, lab, dx=None):
    """Return statistics on common tracks only, including missing observations."""
    import score

    if not len(pts):
        return [0, 0, 0, None, None]
    raw = score.flow(a, b, pts)
    norm = score.flow(normalize(a), normalize(b), pts)
    shared = raw[0] & norm[0]
    bins = [shared & (lab == i) for i in REGIONS]
    n = [int(t.sum()) for t in bins]
    if min(n) < 6:
        return [*n, None, None]

    def read(d):
        l, r, g = [np.median(d[indices], axis=0) for indices in bins]
        mean = (l + r) * 0.5
        if dx is not None:
            return float(np.linalg.norm(mean - (dx, 0)))
        return float(np.linalg.norm(mean - g))

    return [*n, read(raw[1]), read(norm[1])]


def measure(x, mesh, segment, offset):
    import cv2
    import score

    native = x.shape[1:] == (512, 768, 3)
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in x]
    rows = []
    last = None
    for index, i in enumerate(offsets(offset, len(x))):
        last = score.sample(x[i], mesh, native_grid=native) or last
        if last is None:
            raise ValueError("Missing face")
        pts, labels = sites(
            gray[i],
            score.zone(
                x[i], last, segment, step=6 if native else 4, native_grid=native
            ),
        )
        for dt in SPANS:
            rows.append([i, dt, *both(gray[i], gray[i + dt], pts, labels)])
        if index % 8 == 0:
            for dx in (0, 2):
                rows.append(
                    [i, -dx, *both(gray[i], shift(gray[i], dx), pts, labels, dx)]
                )
    return rows


def main():
    parser = argparse.ArgumentParser()
    panel = parser.add_mutually_exclusive_group()
    panel.add_argument("--isolate", action="store_true")
    panel.add_argument("--band", action="store_true")
    panel.add_argument("--pose", action="store_true")
    panel.add_argument("--observed", action="store_true")
    panel.add_argument("--dose", action="store_true")
    panel.add_argument("--forecast", action="store_true")
    panel.add_argument("--harmonic", action="store_true")
    panel.add_argument("--quarters", action="store_true")
    panel.add_argument("--duration", action="store_true")
    panel.add_argument("--budget", action="store_true")
    panel.add_argument("--repeat", action="store_true")
    panel.add_argument("--raster", action="store_true")
    args = parser.parse_args()
    sources = SOURCE
    if args.raster:
        from .published_grid import MOTION

        sources = MOTION
    shape = (512, 768, 3) if args.raster else (384, 512, 3)
    if args.quarters:
        from .provisional import TRIALS

        sources = {"cuelast": ("joint",), **TRIALS}
    if args.duration:
        from .prompt_length import TRIALS as DURATION

        sources = DURATION
        args.quarters = True
    if args.repeat:
        from .quarter_input import FRESH

        sources = FRESH
        args.quarters = True
    if args.budget:
        from .quarter_input import TRIALS as BUDGET

        sources = BUDGET
        args.quarters = True
    if args.band:
        from .feature_band import METHODS

        sources = {"bodyband": METHODS}
    if args.pose:
        from .body_text import METHODS

        sources = {"bodytext": METHODS}
    if args.observed:
        from .observed import METHODS

        sources = {"bodykeys": METHODS}
    if args.dose:
        from .isolate import RealTail

        sources = {"bodydose": RealTail.methods}
    if args.forecast:
        from .continuation import BODY

        sources = {"bodyfill": BODY}
    if args.harmonic:
        from .harmonic import SCHEDULE

        sources = {"harmonic": tuple(SCHEDULE)}
    if args.isolate:
        from .isolate import METHODS

        sources = {"striplight": METHODS}
    import mediapipe as mp
    import score
    from inputs import ROOT

    cache = {}
    joins = {}
    n = 0
    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh,
        mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=0
        ) as segment,
    ):
        for source, arms in sources.items():
            src = ROOT.parent / source
            clips = score.rows(src / "clips.jsonl")
            if json.loads((src / "complete.json").read_text())["clips"] != len(clips):
                raise ValueError("Unfinished source")
            for row in clips:
                if row["method"] not in arms:
                    continue
                key = row["digest"], row["offset"]
                if key not in cache:
                    x = np.load(
                        src / (key[0] + ".npy"), mmap_mode="r", allow_pickle=False
                    )
                    if (
                        score.sha(x) != key[0]
                        or x.shape[0] not in CLIP_TICKS
                        or x.shape[1:] != shape
                    ):
                        raise ValueError("Wrong source")
                    cache[key] = measure(x, mesh, segment, key[1])
                    if args.quarters:
                        from phase3.score_seams import changes

                        joins[key] = changes(x, key[1], 8)["boundaries"]
                fields = {
                    k: row[k] for k in ("key", "shift", "method", "digest", "offset")
                }
                score.append("span.jsonl", dict(**fields, job=source, steps=cache[key]))
                if args.quarters:
                    score.append(
                        "eighth.jsonl", dict(**fields, job=source, joins=joins[key])
                    )
                n += 1
                if n % 8 == 0:
                    print(n, flush=True)
    if n != 32 * sum(len(x) for x in sources.values()):
        raise ValueError("Missing matched starts")
    (ROOT / "complete.json").write_text(json.dumps({"rows": n, "spans": SPANS}))


if __name__ == "__main__":
    main()
