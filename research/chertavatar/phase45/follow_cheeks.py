"""Landmark-following RGB probes on the already paired whole/split windows."""

import argparse
import csv
import hashlib
import json

import numpy as np

from .follow_parts import manifest
from .follow_scope import rgb

OVAL = [
    10,
    109,
    67,
    103,
    54,
    21,
    162,
    127,
    234,
    93,
    132,
    58,
    172,
    136,
    150,
    149,
    176,
    148,
    152,
    377,
    400,
    378,
    379,
    365,
    397,
    288,
    361,
    323,
    454,
    356,
    389,
    251,
    284,
    332,
    297,
    338,
]
RANGES = {"call04": [(0, 52), (174, 186), (270, 318)], "call09": [(0, 52), (195, 235)]}
ARMS = ("whole", "plain", "trim")


def inventory(parent, whole, first, base, other):
    for key, spans in RANGES.items():
        for arm in ARMS:
            seen = {}
            folders = (
                [whole]
                if arm == "whole"
                else ([first, base] if key == "call04" else [other])
            )
            expected = "whole-" + key if arm == "whole" else arm
            for name in folders:
                folder = parent / name
                windows = (
                    spans
                    if arm == "whole"
                    else json.loads((folder / "complete.json").read_text())["windows"]
                )
                for rec in manifest(folder / "decodes.jsonl"):
                    i = rec["i"]
                    if rec["arm"] != expected or not any(
                        a <= i < b for a, b in windows
                    ):
                        continue
                    if i in seen:
                        raise ValueError("Duplicate source RGB")
                    seen[i] = (folder, rec)
            if sorted(seen) != [i for a, b in spans for i in range(a, b)]:
                raise ValueError("Unmatched window")
            yield key, arm, seen


def ycc(pixels):
    r, g, b = pixels.astype(float).mean(axis=0)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return np.array([y, (b - y) * 0.564, (r - y) * 0.713])


def green(x):
    r, g = x[:, 0], x[:, 1]
    return (g >= 192) & (g.astype(np.int16) - r >= 96)


def measure(pic, xy, allow_partial=False, cheek_support=False):
    """Cheek centers move with the face. Geometric masks include eyes and mouth."""
    import cv2

    if (
        xy.ndim != 2
        or xy.shape[0] < 468
        or xy.shape[1] != 2
        or not np.isfinite(xy).all()
    ):
        return None
    pts = xy[OVAL]
    p = np.rint(0.80 * pts + 0.20 * pts.mean(axis=0)).astype(np.int32)
    cheek = np.rint(
        [xy[j].mean(axis=0) for j in ([117, 205, 36], [346, 425, 266])]
    ).astype(int)
    radius = round(0.035 * np.linalg.norm(xy[234] - xy[454]))
    h, w = pic.shape[:2]
    if (
        radius < 2
        or (not allow_partial and (np.any(p < 0) or np.any(p >= [w, h])))
        or np.any(cheek < radius)
        or np.any(cheek + radius >= [w, h])
    ):
        return None
    poly = np.zeros(pic.shape[:2], dtype=np.uint8)
    cv2.fillPoly(poly, [p], 1)
    mask = np.zeros_like(poly)
    for x, y in cheek:
        cv2.circle(mask, (int(x), int(y)), radius, 1, -1)
    support = poly
    if cheek_support:
        # Keep both original measurement disks and the central probe unchanged.
        # Test cheek inclusion separately, within the face contour inset 4%.
        support = np.zeros_like(poly)
        outline = np.rint(0.96 * pts + 0.04 * pts.mean(axis=0)).astype(np.int32)
        cv2.fillPoly(support, [outline], 1)
    if np.any(mask > support) or np.count_nonzero(poly) < 100:
        return None
    sample = pic[mask != 0]
    values = ycc(sample)
    inner = green(pic[poly != 0])
    return [*values, float(green(sample).mean()), float(inner.mean())], (
        p,
        cheek,
        radius,
    )


def draw(pic, region):
    import cv2

    poly, points, r = region
    out = pic.copy()
    cv2.polylines(out, [poly], True, (255, 210, 50), 1)
    for x, y in points:
        cv2.circle(out, (int(x), int(y)), r, (255, 80, 80), 1)
    return out


def main():
    import cv2
    import mediapipe
    from inputs import ROOT
    from PIL import Image, ImageDraw

    p = argparse.ArgumentParser()
    p.add_argument("--cheek-support", action="store_true")
    p.add_argument(
        "--visible",
        action="store_true",
        help="Keep fully visible cheek disks when part of the forehead leaves the frame",
    )
    for k in ("whole", "first04", "late04", "source09"):
        p.add_argument(k)
    a = p.parse_args()
    cv2.setNumThreads(1)
    rows = []
    with mediapipe.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as model:
        for who, arm, items in inventory(
            ROOT.parent, a.whole, a.first04, a.late04, a.source09
        ):
            proof = hashlib.sha256()
            watch = {}
            warm = [[], []]
            means = [None, None]
            with (ROOT / f"{who}-{arm}.csv").open("x", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(
                    ["i", "mirror", "ok", "y", "cb", "cr", "green", "inner"]
                    + (["partial"] if a.visible else [])
                )
                for block, (folder, rec) in sorted(items.items()):
                    frames = rgb(folder, rec)
                    proof.update(bytes.fromhex(rec["sha"]))
                    for j, pic in enumerate(frames):
                        i = 32 * block + j
                        for m in (0, 1):
                            view = np.ascontiguousarray(pic[:, ::-1] if m else pic)
                            detected = model.process(view).multi_face_landmarks
                            result = None
                            if detected:
                                xy = np.asarray(
                                    [
                                        [q.x * 512, q.y * 384]
                                        for q in detected[0].landmark
                                    ]
                                )
                                result = measure(view, xy, a.visible, a.cheek_support)
                            if result is None:
                                wr.writerow([i, m, 0] + [""] * (5 + int(a.visible)))
                                continue
                            val, mask = result
                            outside = int(
                                np.any(mask[0] < 0) or np.any(mask[0] >= [512, 384])
                            )
                            wr.writerow(
                                [i, m, 1, *val] + ([outside] if a.visible else [])
                            )
                            if i < 800:
                                warm[m].append(val[:3])
                            if i == 0 or i >= 800:
                                if not warm[m]:
                                    continue
                                if i >= 800 and means[m] is None:
                                    means[m] = np.median(warm[m], axis=0)
                                base = means[m] if i >= 800 else np.array(val[:3])
                                metrics = {
                                    "start": -i,
                                    "light": abs(val[0] - base[0]),
                                    "tint": np.linalg.norm(val[1:3] - base[1:3]),
                                    "green": val[4],
                                }
                                for name, score in metrics.items():
                                    k = (m, name)
                                    if k not in watch or score > watch[k][0]:
                                        watch[k] = (score, i, draw(view, mask))
            sheet = Image.new("RGB", (4 * 352, 2 * 288))
            brush = ImageDraw.Draw(sheet)
            for col, name in enumerate(("start", "light", "tint", "green")):
                for m in (0, 1):
                    if (m, name) in watch:
                        score, i, pic = watch[m, name]
                        x, y = 352 * col, 288 * m
                        brush.text(
                            (x + 3, y + 3),
                            f"{who} {arm} {name} {i} flip {m}",
                            fill="white",
                        )
                        sheet.paste(
                            Image.fromarray(pic).resize((352, 264)), (x, y + 22)
                        )
            sheet.save(ROOT / f"{who}-{arm}.jpg", quality=95)
            rows.append(
                {
                    "portrait": who,
                    "arm": arm,
                    "blocks": len(items),
                    "proof": proof.hexdigest(),
                }
            )
            print(who, arm, len(items), flush=True)
    (ROOT / "complete.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
