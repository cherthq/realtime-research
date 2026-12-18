"""Check whether long-run stability is explained by a motion collapse.

Use only predetermined pairs of visible endpoints, including across seams.
Match the same clock and audio phase. Report trajectories with missing
observations rather than crediting a black or untrackable frame as still.
"""

import argparse
import hashlib
import json
from collections import deque
from multiprocessing import get_context

import numpy as np

from .horizon import CYCLE, TICKS, sample
from .intervals import write

LAGS = (8, 32, 64)


def visible(t):
    return (89 + t) % 25 != 24


def source(src, rows):
    for i, row in enumerate(rows):
        frames = np.load(src / f"sample-{i}.npy", allow_pickle=False)
        if (
            row["i"] != i
            or hashlib.sha256(frames.tobytes()).hexdigest() != row["sampled"]
        ):
            raise ValueError("Mismatched samples")
        for t, rgb in zip(sample(i, len(rows)), frames, strict=True):
            if t % 8 == 2:
                yield int(i * TICKS + t), rgb


def pairs(frames):
    # Keep nine snapshots, never materialize the entire video.
    q = deque(maxlen=1 + max(LAGS) // 8)
    it = iter(frames)
    while True:
        while len(q) < q.maxlen:
            v = next(it, None)
            if v is None:
                break
            if q and v[0] != q[-1][0] + 8:
                raise ValueError("Incomplete path")
            q.append(v)
        if len(q) < 2:
            return
        t, rgb = q[0]
        if visible(t):
            ends = {k: q[k // 8][1] for k in LAGS if k // 8 < len(q) and visible(t + k)}
            if ends:
                yield t, rgb, ends
        q.popleft()


def collect(job):
    from inputs import ROOT

    from .drift import validate
    from .horizon import audio

    src = ROOT.parent / job
    cfg, _, rows = validate(src)
    raw = audio(len(rows), cfg.get("mixture", False))[: len(rows) * 32 * 1920]
    results = measure(job, cfg["portrait"], raw, source(src, rows))
    write(ROOT / (job + ".csv"), results)
    return len(results)


def measure(job, key, raw, frames):
    import cv2
    import mediapipe as mp
    import score

    from phase4.shoulder_path import calibration
    from phase4.torso import GRID, LUT, drift

    cv2.setNumThreads(1)
    calibration()
    power = np.mean((raw.reshape(-1, 1920).astype(float) / 32768) ** 2, 1)
    results = []

    def gray(im):
        return cv2.LUT(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), LUT)

    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh,
        mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=0
        ) as segment,
    ):
        for t, rgb, ends in pairs(frames):
            face = score.sample(rgb, mesh)
            zone = score.zone(rgb, face, segment, step=GRID) if face else None
            a = gray(rgb)
            for k, b in ends.items():
                points = 0
                speed = None
                if zone is not None:
                    _, _, sizes, speed = drift(a, gray(b), zone, k)
                    points = min(sizes)
                results.append(
                    {
                        "run": job,
                        "key": key,
                        "t": t,
                        "lag": k,
                        "cycle": t // (32 * CYCLE),
                        "power": int((power[t : t + k] > 10 ** (-42 / 10)).sum()),
                        "points": points,
                        "px": speed * k if speed is not None else None,
                    }
                )
            if t % 3200 == 2:
                print(job, t // 25, flush=True)
    return results


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+")
    args = p.parse_args()
    if not 1 <= len(args.jobs) <= 4 or len(set(args.jobs)) != len(args.jobs):
        raise ValueError("Up to four unique rollouts at once")
    with get_context("spawn").Pool(len(args.jobs)) as pool:
        sizes = pool.map(collect, args.jobs)
    if len(set(sizes)) != 1:
        raise ValueError("Unmatched clock")
    (ROOT / "complete.json").write_text(
        json.dumps(dict(zip(args.jobs, sizes, strict=True)))
    )


if __name__ == "__main__":
    main()
