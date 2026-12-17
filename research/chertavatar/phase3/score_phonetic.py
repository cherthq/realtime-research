"""CPU cross-check on the same audio anchors, without shift-dependent padding.

Based on Chung and Zisserman's SyncNet (ACCVW 2016). These are calibrated
distances, not the official confidence from its 15-tick padding scheme.
An offset > 0 means the corresponding mouth was found later in the video.
"""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

from .media_clock import origin
from .regions import DECREASE, TRANSITION

RADIUS = 6
MODEL = "41b85aed0006546cb2d6dc9180c5bc3dac737ab80eff643022e397a349c30c22"
WEIGHT = "961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442"
PANELS = {
    "final": ("native", "checkpoint", "balance"),
    "offset": ("align0", "plus2", "plus4"),
    "voicehold": ("hold0", "hold4"),
    "stack": ("native", "balance", "joint", "tracked"),
    "sinkpair": ("balance", "ambient", "isolated"),
    "wide6": ("native", "balance", "joint"),
    "ceiling": ("native", "balance", "trimmed"),
    "dialog": ("cue0", "cueSoft", "cueFull", "cueBefore"),
    "recheck": ("joint0", "jointCue"),
    "lipcue": ("lip0", "lipSoft", "lipPast"),
}

CHECKS = {
    **PANELS,
    "releasecue": DECREASE,
    "mouthmap": ("joint0", "jointCue", *TRANSITION),
}


def score_curve(audio, video, active, *, start=0, delay=0):
    """Same voiced positions for each candidate and each simulated delay."""
    if video.ndim != 2 or audio.ndim != 2 or audio.shape[1] != video.shape[1]:
        raise ValueError("Expected two compatible embeddings")
    if len(active) != len(audio) or abs(delay) > 3 or start not in (0, 1):
        raise ValueError("Unexpected video or audio time base")
    positions = np.arange(1 + 3 + RADIUS, len(audio) - 3 - RADIUS)
    t = positions[np.asarray(active, dtype=bool)[positions]]
    if len(t) < 8 or start + len(video) < len(audio):
        raise ValueError("Insufficient voiced support")
    d = np.asarray(
        [
            np.linalg.norm(video[t + i - delay - start] - audio[t], axis=1).mean()
            for i in range(-RADIUS, RADIUS + 1)
        ]
    )
    if not np.isfinite(d).all():
        raise ValueError("Nonfinite features")
    best = np.argmin(d)
    return {
        "windows": len(t),
        "distance": float(d[RADIUS]),
        "best": float(d[best]),
        "separation": float(np.median(d) - d[best]),
        "lag_ms": 40 * (int(best) - RADIUS),
    }


def setup():
    from inputs import digest

    root = Path(os.environ["CHERT_SYNCNET"])
    file = root / "SyncNetModel.py"
    state = root / "syncnet_v2.model"
    if digest(file) != MODEL or digest(state) != WEIGHT:
        raise ValueError("Use the pinned SyncNet code and weights")
    for key in ("CHERT_TORCH_PACKAGES", "CHERT_MFCC_PACKAGES"):
        if os.getenv(key):
            sys.path.append(os.environ[key])
    import torch

    torch.set_num_threads(3)
    spec = importlib.util.spec_from_file_location("chert_sync", file)
    net = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(net)
    model = net.S()
    model.load_state_dict(torch.load(state, weights_only=True, map_location="cpu"))
    return model.cpu().eval()


def speech(model, path, n):
    import torch
    from python_speech_features import mfcc
    from scipy.signal import resample_poly

    samples = np.fromfile(path, dtype="<i2")
    if len(samples) < (n + 1) * 1920:
        raise ValueError("Source too short")
    x = resample_poly(samples.astype(float), 1, 3)
    f = mfcc(np.rint(x).clip(-32768, 32767).astype(np.int16), 16000).T
    data = torch.from_numpy(
        np.stack([f[:, 4 * i : 4 * i + 20] for i in range(n - 4)])
    ).float()
    observed = samples[: n * 1920].astype(float).reshape(n, -1)
    ms = np.mean((observed / 32768) ** 2, axis=1)
    active = np.convolve(ms, np.full(5, 0.2), mode="valid") > 10 ** (-42 / 10)
    with torch.inference_mode():
        return model.forward_aud(data[:, None]).numpy(), active


def vision(mesh, model, rgb):
    import cv2
    import torch

    # Fixed crop across this short excerpt. No tongue or expression tracking.
    h, w = rgb.shape[1:3]
    boxes = []
    for frame in rgb[::5]:
        r = mesh.process(frame)
        if r.multi_face_landmarks:
            a = np.asarray(
                [(q.x * w, q.y * h) for q in r.multi_face_landmarks[0].landmark]
            )
            boxes.append(
                [*np.mean([a.max(0), a.min(0)], axis=0), np.ptp(a, axis=0).max()]
            )
    if len(boxes) < len(rgb[::5]) * 0.75:
        raise ValueError("Insufficient face coverage")
    x, y, side = np.median(boxes, axis=0)
    if side < 40:
        raise ValueError("Face too small")
    # Mirror the asymmetric crop from the original preprocessing. Input is BGR.
    size = round(1.4 * side)
    center = (x, y + 0.2 * side)
    left, top = [round(c - size / 2) for c in center]
    pads = (
        max(0, -top),
        max(0, top + size - h),
        max(0, -left),
        max(0, left + size - w),
    )
    u, v = left + pads[2], top + pads[0]

    def crop(frame):
        full = cv2.copyMakeBorder(
            frame, *pads, cv2.BORDER_CONSTANT, value=(110, 110, 110)
        )
        return cv2.resize(full[v : v + size, u : u + size], (224, 224))[:, :, ::-1]

    bgr = np.stack([crop(a) for a in rgb])
    frames = torch.from_numpy(bgr).permute(3, 0, 1, 2).float()
    windows = frames.unfold(1, 5, 1).permute(1, 0, 4, 2, 3)
    with torch.inference_mode():
        return torch.cat(
            [model.forward_lip(q.contiguous()) for q in windows.split(12)]
        ).numpy()


def run(job):
    import cv2
    import mediapipe as mp
    import score
    from inputs import ASSETS, ROOT, cases

    cv2.setNumThreads(1)
    model = setup()
    source = {d["key"]: d for d in cases()}
    speech_cache = {}
    cache = {}
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1
    ) as mesh:
        for key, d in source.items():
            i = int(key.split("-")[1])
            if i in speech_cache:
                continue
            folder = ASSETS / "continuous" / d["source"]
            n = round(25 * d["pause"][1]) + 27
            audio, active = speech_cache[i] = speech(model, folder / "recorded.pcm", n)
            if job == "reference":
                cap = cv2.VideoCapture(str(folder / "reference.mp4"))
                try:
                    frames = []
                    for _ in range(n - origin(key)):
                        ok, img = cap.read()
                        if not ok:
                            raise ValueError("Incomplete reference")
                        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                finally:
                    cap.release()
                v = vision(mesh, model, np.stack(frames))
                for j in (-3, 0, 3):
                    val = score_curve(audio, v, active, start=origin(key), delay=j)
                    score.append("speech.jsonl", dict(case=i, insert_ms=j * 40, **val))
                    print(i, j, val)
        count = 0
        if job != "reference":
            folder = ROOT.parent / job
            clips = score.rows(folder / "clips.jsonl")
            if (
                len(clips)
                != json.loads((folder / "complete.json").read_text())["clips"]
            ):
                raise ValueError("Incomplete panel")
            for row in clips:
                if row["method"] not in CHECKS[job]:
                    continue
                z = row["digest"]
                if z not in cache:
                    frame = np.load(
                        folder / (z + ".npy"), mmap_mode="r", allow_pickle=False
                    )
                    if frame.dtype != np.uint8 or score.sha(frame) != z:
                        raise ValueError("Wrong source pixels")
                    cache[z] = vision(mesh, model, frame)
                audio, active = speech_cache[int(row["key"].split("-")[1])]
                if len(cache[z]) != len(audio):
                    raise ValueError("Unexpected time base")
                label = {k: row[k] for k in ("key", "shift", "method", "digest")}
                val = score_curve(audio, cache[z], active)
                score.append("speech.jsonl", dict(**label, **val))
                count += 1
                if count % 10 == 0:
                    print(job, count)
    (ROOT / "complete.json").write_text(
        json.dumps(
            {
                "rows": count if job != "reference" else len(speech_cache) * 3,
                "source": job,
                "model": MODEL,
                "weights": WEIGHT,
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=["reference", *CHECKS])
    run(p.parse_args().job)
