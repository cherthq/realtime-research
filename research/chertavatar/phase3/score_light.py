"""Verify dynamic cue parity and produce private paired lighting replays."""

import json
import sys
from contextlib import nullcontext

import cv2
import numpy as np
import score
from inputs import ROOT, digest

from .score_review import write


def load(folder, key, length):
    value = np.load(folder / (key + ".npy"), mmap_mode="r", allow_pickle=False)
    if (
        value.shape != (length, 384, 512, 3)
        or value.dtype != np.uint8
        or score.sha(value) != key
    ):
        raise ValueError("Bad review sample")
    return value


def luma(image):
    return float(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).mean())


def face_y(mesh, image):
    from phase1_scale_score import align

    _, gray, _ = align(mesh, np.ascontiguousarray(image))
    return float(gray[7:76, 8:104].mean()) if gray is not None else np.nan


def record(person, method, series, keep, name):
    tone = np.asarray(series)
    finite = np.isfinite(tone[keep])
    if finite.mean() < 0.9:
        raise ValueError("Too many missed frames")
    valid_steps = finite[:-1] & finite[1:]
    steps = (np.abs(np.diff(tone[keep])) / np.diff(keep))[valid_steps]
    score.append(
        name + ".jsonl",
        {
            "key": person,
            "method": method,
            "frames": len(keep),
            "misses": int((~finite).sum()),
            "median_drift": float(np.nanmedian(np.abs(tone[keep]))),
            "drift95": float(np.nanquantile(np.abs(tone[keep]), 0.95)),
            "step": float(np.median(steps)),
            "step95": float(np.quantile(steps, 0.95)),
            "max_step": float(steps.max()),
        },
    )
    return [round(abs(v), 4) if np.isfinite(v) else None for v in tone]


def render(job, mesh):
    folder = ROOT.parent / job
    meta = json.loads((folder / "protocol.json").read_text())
    done = json.loads((folder / "complete.json").read_text())
    local = mesh is not None
    blocks = 24 if local else 36
    if not meta["use_cues"] or not meta["retain_pairs"] or meta["blocks"] != blocks:
        raise ValueError("Expected a calibrated cue experiment")
    pcm = folder / "recorded.pcm"
    if digest(pcm) != meta["pcm"] or pcm.stat().st_size != (32 * blocks + 7) * 1920 * 2:
        raise ValueError("PCM changed")
    data = score.rows(folder / "blocks.jsonl")
    guards = {r["portrait"]: r for r in score.rows(folder / "guards.jsonl")}
    items = {(r["portrait"], r["method"], r["i"]): r for r in data}
    if len(items) != len(data) or len(data) != done["n"]:
        raise ValueError("Missing measurements")
    other = {"track": "tracked", "field": "subpixel"}.get(job, "portrait")
    methods = ["balance", other] if local else ["cue", "balance"]
    if job == "field":
        methods.append("field")
    if job == "polish":
        methods = ["balance", "shrink", "fp32"]
    count = 0
    for person in meta["portraits"]:
        if person not in {
            "call02",
            "call07",
            "call08",
            "call10",
            "call09",
            "call03",
            "call04",
            "call06",
        }:
            raise ValueError("Unknown input")
        initial = load_initial(folder, person, guards[person]["initial"])
        start = luma(initial)
        origin = face_y(mesh, initial) if local else None
        face = [[] for _ in methods]
        rgb = np.empty((blocks * 32, 384, 1024, 3), np.uint8)
        values = [[] for _ in methods]
        for i in range(blocks):
            pair = [items[person, m, i] for m in methods]
            if any(
                pair[0][k] != r[k]
                for r in pair[1:]
                for k in ("noise", "latent", "silence")
            ):
                raise ValueError("Appearance intervention changed denoising")
            for col, r in enumerate(pair):
                clip = load(folder, r["full_sha"], 32)
                if score.sha(clip[::4]) != r["sha"]:
                    raise ValueError("Not the samples scored for motion")
                if col < 2:
                    rgb[i * 32 : i * 32 + 32, :, col * 512 : col * 512 + 512] = clip
                values[col].extend(luma(frame) - start for frame in clip)
                if local:
                    face[col].extend(face_y(mesh, frame) - origin for frame in clip)
        # Distinguish drift from frame-to-frame global brightness variation.
        # Use the display mask, reporting increments per native clock tick.
        ticks = np.arange(len(rgb))
        keep = ticks[(89 + ticks) % 25 != 24]
        lines = []
        for method, series, region in zip(methods, values, face, strict=True):
            points = record(person, method, series, keep, "changes")
            if local:
                points = record(person, method, region, keep, "faces")
            lines.append(points)
        name = "light-" + person
        points = write(ROOT / (name + ".mp4"), rgb, {"offset": 0}, pcm)
        score.append(
            "segments.jsonl",
            {
                "name": name,
                "change": lines[:2],
                "methods": methods[:2],
                "frames": points,
                "ticks": len(rgb),
                "offset": 0,
                "pause": [blocks // 3 * 1.28, blocks // 2 * 1.28],
                "stress": False,
            },
        )
        print(person, points, flush=True)
        del rgb
        count += 1
    (ROOT / "complete.json").write_text(json.dumps({"pairs": count}))


def load_initial(folder, person, key):
    initial = np.load(folder / (person + ".npy"), allow_pickle=False)
    if initial.shape != (8, 384, 512, 3) or score.sha(initial) != key:
        raise ValueError("Invalid initial reference")
    return initial[-1]


def main(job):
    cv2.setNumThreads(1)
    context = nullcontext()
    if job in ("face", "track", "field", "polish"):
        import mediapipe as mp

        context = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        )
    with context as mesh:
        render(job, mesh)


if __name__ == "__main__":
    main(sys.argv[1])
