"""Isolate the study's CPU-only landmark dependencies from the CUDA stack."""

import json
import sys
from pathlib import Path

import mediapipe as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replay"))
from score import mouth_ratio

size = 32 * 384 * 512 * 3
with mp.solutions.face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
) as mesh:
    print("ready", flush=True)
    while raw := sys.stdin.buffer.read(size):
        frames = np.frombuffer(raw, np.uint8).reshape(32, 384, 512, 3)
        ratios = [mouth_ratio(mesh, frame) for frame in frames]
        print(json.dumps(ratios, allow_nan=False), flush=True)
