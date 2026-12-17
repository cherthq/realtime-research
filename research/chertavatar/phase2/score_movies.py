"""Inspect the compressed private replays. No training or recognition."""

import argparse
import json

import cv2
import mediapipe as mp
import numpy as np
from inputs import ROOT
from score import append, mouth_ratio, rows, shift

from .sound import ffmpeg, soundtrack


def inspect(movie, turn, mesh, *, size=(512, 384)):
    if size not in ((512, 384), (640, 480)):
        raise ValueError("Unsupported replay geometry")
    w, h = size
    stamps = json.loads(
        ffmpeg(
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(movie),
        )
    )["frames"]
    ts = np.array([float(t["best_effort_timestamp_time"]) for t in stamps])
    expected = np.array(
        [
            (packet[3] + i * 960) / 24000
            for packet in turn["packets"]
            for i in range(packet[1])
        ]
    )
    if len(ts) > len(expected) or np.min(np.diff(ts)) <= 0:
        raise ValueError("Video frame count or timestamp error")
    y0 = turn["marker_ms"] / 1000
    y1 = y0 + turn["delay_ms"] / 1000
    pcm = soundtrack(movie)
    if ts[-1] < y1 or len(pcm) / 24000 < ts[-1] - 0.02:
        raise ValueError("Incomplete answer")
    # Threshold on the decoded AAC track, starting at the first output packet.
    # The mixed caller track ends at the input marker. Ignore codec ringing there.
    first = next(p for p in turn["packets"] if p[2])
    start = first[3]
    frame = pcm[start:].astype(float)
    levels = np.mean(frame[: len(frame) // 480 * 480].reshape(-1, 480) ** 2, 1)
    active = levels > (32768 * 10 ** (-46 / 20)) ** 2
    if not active.any():
        raise ValueError("No audible reply on the decoded audio track")
    onset = (start + int(np.flatnonzero(active)[0]) * 480) / 24000
    got = []
    change = []
    motion = []
    mean_luma = []
    prev = None
    stream = cv2.VideoCapture(str(movie))
    try:
        while True:
            ok, image = stream.read()
            if not ok:
                break
            if image.shape != (h, w, 3):
                raise ValueError("Unexpected frame dimensions")
            # Verify every native frame before measuring on the same grid.
            if w != 512:
                image = cv2.resize(image, (512, 384), interpolation=cv2.INTER_AREA)
            got.append(mouth_ratio(mesh, cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
            im = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            change.append(cv2.absdiff(im, prev).mean() if prev is not None else 0.0)
            motion.append(shift(prev, im))
            mean_luma.append(im.mean())
            prev = im
    finally:
        stream.release()
    if len(got) != len(ts):
        raise ValueError("Video decoder skipped frames")
    mouth = np.array(got, dtype=float)
    waiting = (ts >= y0) & (ts < y1 - 0.08) & np.isfinite(mouth)
    voiced = (ts >= y1) & (ts < y1 + 0.4) & np.isfinite(mouth)
    if not waiting.any() or not voiced.any():
        raise ValueError("Incomplete landmark coverage")

    # Compare the seam with local step sizes in the same clip, not with a
    # different speaker. An outlier is a review flag, not a naturalness score.
    def seam(label, i):
        if not 1 <= i < len(got):
            return {}
        head, body = motion[i]
        nearby = change[max(1, i - 12) : i] + change[i + 1 : i + 13]
        return {
            label + "_luma": abs(mean_luma[i] - mean_luma[i - 1]),
            label + "_ratio": change[i] / max(0.01, float(np.median(nearby))),
            label + "_head": head,
            label + "_torso": body,
        }

    back = next((p[0] for p in turn["packets"] if not p[2] and p[3] > start), 0)
    # A packet edge may already be unusually large during continuous listening.
    # Match the same spot in the 32-tick cycle, omit startup and the next block,
    # and keep the neighbouring steps clear of the first speech packet.
    ordinary = [
        i
        for i, _, samples, *_ in turn["packets"]
        if not samples and i > 57 and i + 12 < first[0] and (first[0] - i) % 32 == 0
    ]
    controls = {}
    if ordinary:
        idle_change = float(np.median([change[i] for i in ordinary]))
        controls = {
            "idle_ratio": float(
                np.median([seam("idle", i)["idle_ratio"] for i in ordinary])
            ),
            "idle_change": idle_change,
            "entry_vs_idle": change[first[0]] / max(0.01, idle_change),
        }
    # A geometric diagnostic only. A resting mouth may be open.
    return {
        "name": turn["name"],
        "width": w,
        "height": h,
        "method": turn["mode"],
        "phase": turn["phase"],
        "frames": len(ts),
        "max_frame_ms": 1000 * np.diff(ts).max(),
        "stamp_error_ms": 1000 * np.max(np.abs(ts - expected[: len(ts)])),
        "onset_error_ms": 1000 * (onset - y1),
        "missing": int(np.isnan(mouth).sum()),
        "wait_frames": int(waiting.sum()),
        "open_frames": int((mouth[waiting] > 0.08).sum()),
        "wait_median": float(np.median(mouth[waiting])),
        "wait_std": float(np.std(mouth[waiting])),
        "early_range": float(np.ptp(mouth[voiced])),
        "max_change": float(np.max(change)),
        "entry_change": change[first[0]],
        "idle_boundary_count": len(ordinary),
        **controls,
        **seam("entry", first[0]),
        **seam("return", back),
        "cut_ms": turn["cut_ms"],
    }


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+")
    args = p.parse_args()
    count = 0
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as mesh:
        for name in args.jobs:
            src = ROOT.parent / name
            done = json.loads((src / "complete.json").read_text())
            turns = rows(src / "playback.jsonl")
            if len(turns) != done["turns"]:
                raise ValueError("Incomplete playback log")
            clips = list(src.glob("*.mp4"))
            protocol = json.loads((src / "protocol.json").read_text())
            expected = {
                f"{key}-{protocol['phases'][0]}-{method}.mp4"
                for key in protocol["traces"]
                for method in protocol["methods"]
            }
            if {movie.name for movie in clips} != expected:
                raise ValueError("Missing or unexpected replay")
            for movie in sorted(clips):
                (row,) = [
                    r
                    for r in turns
                    if f"{r['name']}-{r['phase']}-{r['mode']}.mp4" == movie.name
                ]
                size = tuple(protocol.get("resolution", (512, 384)))
                result = inspect(movie, row, mesh, size=size)
                append("movies.jsonl", dict(job=name, **result))
                count += 1
                print(count, name, movie.stem, result["frames"], flush=True)
    (ROOT / "complete.json").write_text(json.dumps({"clips": count}))


if __name__ == "__main__":
    main()
