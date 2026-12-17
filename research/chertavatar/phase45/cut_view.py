"""Measure visible lip excursions independently of a packet's residual duration."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from . import intervals, landmarks, local_av


def windows(r, n, wave):
    """Intervals use the 24 kHz audio sample clock on the recorded VM."""
    if r.get("cut_ms") is None or r["residual_peak"] != 0:
        raise ValueError("Need a clean recorded cut")
    speech = [(p[3], p[3] + p[1] * 960) for p in r["packets"] if p[2]]
    begin = speech[0][0]
    at = round((r["marker_ms"] + r["delay_ms"] + r["cut_ms"] + r["cut_error_ms"]) * 24)
    limits = [p[3] for p in r["packets"] if not p[2] and p[3] >= at]
    if not limits or at < begin:
        raise ValueError("Missing recovery")
    idle = min(limits)
    end = max(at, max(q for _, q in speech))
    if (
        end > idle
        or abs(end - at - r["stale_video_ms"] * 24) > 1.01
        or abs(idle - at - r["idle_ms"] * 24) > 1.01
    ):
        raise ValueError("Cut timeline mismatch")
    muted = at + round(r["mute_dispatch_ms"] * 24)
    if not at <= muted < len(wave) or np.any(wave[muted:]):
        raise ValueError("Post-cut residual")
    ts = np.arange(n) * 960 + 480
    old = np.flatnonzero((ts >= at) & (ts < end))
    stop = int(np.searchsorted(ts, begin - 5760))
    if stop < len(old) or idle + 9600 > len(wave):
        raise ValueError("Insufficient listening coverage")
    return {
        "prior": np.arange(stop - len(old), stop),
        "stale": old,
        "hold": np.flatnonzero((ts >= end) & (ts < idle)),
        "idle": np.flatnonzero((ts >= idle) & (ts < idle + 9600)),
    }


def summary(values):
    g = np.asarray(values, dtype=float)
    ok = np.isfinite(g)
    valid = g[ok]
    steps = np.abs(np.diff(g))
    steps = steps[np.isfinite(steps)]
    spread = np.ptp(valid) if len(valid) else None
    return {
        "frames": len(g),
        "tracked": len(valid),
        "spread": float(spread) if spread is not None else None,
        "change": float(steps.mean()) if len(steps) else None,
        "strong": int((steps > 0.02).sum()),
        "open_ms": 40 * int((valid > 0.10).sum()),
        "excursion": int(spread >= 0.04) if len(valid) >= 3 else None,
    }


def evaluate(folder, r, mesh):
    x, wave = local_av.recover(folder, r)
    groups = windows(r, len(x), wave)
    meta = {
        k: r[k]
        for k in ("name", "mode", "phase", "cut_ms", "idle_ms", "stale_video_ms")
    }
    for mirror in (0, 1):
        for group, ix in groups.items():
            values = [
                landmarks.sample(mesh, x[i], mirror).get("gape", np.nan) for i in ix
            ]
            yield dict(**meta, window=group, mirror=mirror, **summary(values))


def main():
    import cv2
    import mediapipe

    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    args = ap.parse_args()
    root = Path(os.environ["CHERT_OUTPUT"])
    src = root / args.source
    dst = root / os.environ["CHERT_JOB"]
    rows = [json.loads(s) for s in (src / "playback.jsonl").read_text().splitlines()]
    ids = {(r["name"], r["phase"], r["mode"]) for r in rows}
    if not (src / "complete.json").exists() or not rows or len(rows) != len(ids):
        raise ValueError("Missing or duplicated cut inputs")
    cv2.setNumThreads(1)
    with mediapipe.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as mesh:
        result = [g for r in rows for g in evaluate(src, r, mesh)]
    intervals.write(dst / "excursion.csv", result)
    (dst / "complete.json").write_text(
        json.dumps({"source": args.source, "cuts": len(rows), "tracks": len(result)})
        + "\n"
    )


if __name__ == "__main__":
    main()
