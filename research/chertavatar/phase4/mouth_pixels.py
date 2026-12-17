"""Compare physical mouth-region changes with the landmark excursion estimate.

Use one rectangle determined on the unmodified raw frame for all four
comparisons. Differencing the same locations in two consecutive frames
retains real head motion. The pixel statistic cannot establish lip sync.
"""

import argparse
import json
import math

import numpy as np

from .face_policy import DISPLAY, TRIALS
from .face_score import load_pair, read, ticks


def rectangle(mesh, ref):
    report = mesh.process(ref)
    if not report.multi_face_landmarks:
        raise ValueError("Mouth not located")
    p = report.multi_face_landmarks[0].landmark
    x, y = np.mean([[p[i].x * 512, p[i].y * 384] for i in (13, 14)], axis=0)
    width = math.hypot((p[61].x - p[291].x) * 512, (p[61].y - p[291].y) * 384)
    r = math.ceil(0.72 * width)
    if r < 9 or x < r or x >= 512 - r or y < r or y >= 384 - r:
        raise ValueError("Out of bounds")
    return np.s_[int(y) - r : int(y) + r, int(x) - r : int(x) + r]


def measure(views, previous, area):
    a, b = (img[area].astype(np.float32) for img in views)
    if a.shape != b.shape or a.shape[-1] != 3:
        raise ValueError("Expected paired RGB")
    luma = np.array([0.299, 0.587, 0.114], np.float32)
    diff = b - a
    base = {
        "n": int(diff[:, :, 0].size),
        "rgb": float(np.mean(np.abs(diff))),
        "grey": float(np.mean(np.abs(diff @ luma))),
    }
    if previous is None:
        return base
    u, v = (img[area].astype(np.float32) for img in previous)
    ref = (a - u) @ luma
    alt = (b - v) @ luma
    return {
        **base,
        "energy": float((ref * ref).sum(dtype=np.float64)),
        "other": float((alt * alt).sum(dtype=np.float64)),
        "residual": float(np.square(alt - ref).sum(dtype=np.float64)),
    }


def run(root, mesh, trial):
    import score

    people, n, _ = TRIALS[trial]
    src = root.parent / trial
    idx = read(src / "blocks.jsonl", ("portrait", "method", "i"))
    if len(idx) != n * len(people) * 2:
        raise ValueError("Incomplete trial")
    count = 0
    for who in people:
        last = {}
        for i in range(0, n, 2):
            images, _ = load_pair(src, who, idx, i)
            for t in ticks(i * 32):
                k = t - 32 * i
                area = rectangle(mesh, images["rgb", DISPLAY[0]][k])
                for panel in ("rgb", "coded"):
                    pair = [images[panel, m][k] for m in DISPLAY]
                    gaps = [
                        score.mouth_ratio(mesh, np.ascontiguousarray(y[:, ::-1]))
                        for y in pair
                    ]
                    score.append(
                        "mirror.jsonl",
                        {
                            "key": who,
                            "panel": panel,
                            "tick": t,
                            "first": gaps[0],
                            "second": gaps[1],
                            **measure(pair, last.get(panel), area),
                        },
                    )
                    # Copy the views so old GOPs cannot accumulate in memory.
                    last[panel] = [y.copy() for y in pair]
                    count += 1
        print(who, count, flush=True)
    return count


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trial", choices=list(TRIALS))
    args = cli.parse_args()
    from phase3.score_color import ROOT, mp

    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, refine_landmarks=True
    ) as m:
        n = run(ROOT, m, args.trial)
    (ROOT / "complete.json").write_text(
        json.dumps({"trial": args.trial, "rows": n, "crf": 22, "release": False})
    )


if __name__ == "__main__":
    main()
