"""Measure the decoded transition at the first packet with speech payload."""

import argparse
import json

import cv2
import mediapipe as mp
import numpy as np
import score
from inputs import ROOT

from .video_check import inspect


def pictures(source, row):
    path, start, tick, _ = inspect(source, row)
    capture = cv2.VideoCapture(str(path))
    keep = []
    try:
        for i in range(tick):
            success, frame = capture.read()
            if not success or frame.shape != (384, 512, 3):
                raise ValueError("Missing or malformed picture")
            if start - 8 <= i < start + 24:
                keep.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if capture.read()[0] or len(keep) != 32:
            raise ValueError("Unexpected number of pictures")
    finally:
        capture.release()
    return start, keep


def changes(x, start, mesh, segment):
    rows = score.measure(x, mesh, segment, start - 8 - 89)
    before, after, movement, boundary = [], [], [], None
    prev = None
    for i, face, flow in rows:
        if face is None:
            raise ValueError("Missing face in onset window")
        (before if i < 8 else after).append(face[4])
        if i >= 8:
            if not flow[2] or not any(flow[:2]):
                raise ValueError("No trackable head or shoulders")
            dt = i - prev
            h = np.linalg.norm(flow[2][:2]) / dt
            b = np.mean([np.linalg.norm(f[:2]) for f in flow[:2] if f]) / dt
            if prev < 8:
                a, c = (
                    cv2.cvtColor(x[j], cv2.COLOR_RGB2GRAY).astype(np.float64)
                    for j in (prev, i)
                )
                boundary = {
                    "head": h,
                    "torso": b,
                    "change": np.abs(a - c).mean() / dt,
                    "flash": abs(a.mean() - c.mean()) / dt,
                    "span": dt,
                }
            else:
                movement.append([h, b])
        prev = i
    if boundary is None or len(movement) < 22:
        raise ValueError("Incomplete window")
    head, torso = np.mean(movement, axis=0)
    return {
        **boundary,
        "head_motion": head,
        "torso_motion": torso,
        "speech_range": np.diff(np.percentile(after, [5, 95])).item(),
        "rest": np.mean(before),
        "speech": np.mean(after),
        "peak": np.max(after),
        "frames": len(rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job")
    source = ROOT.parent / parser.parse_args().job
    turns = score.rows(source / "playback.jsonl")
    if len(turns) != json.loads((source / "complete.json").read_text())["turns"]:
        raise ValueError("Incomplete source")
    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh,
        mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=0
        ) as segment,
    ):
        for r in turns:
            start, x = pictures(source, r)
            score.append(
                "onset.jsonl",
                {
                    **{k: r[k] for k in ("name", "phase", "mode")},
                    "tick": start,
                    **changes(x, start, mesh, segment),
                },
            )
    (ROOT / "complete.json").write_text(json.dumps({"rows": len(turns)}))


if __name__ == "__main__":
    main()
