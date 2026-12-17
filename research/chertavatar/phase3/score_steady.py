"""Paired images, scored on one common set of face locations per session."""

import json

import cv2
import mediapipe as mp
import numpy as np
import score
from inputs import ROOT

from . import program
from .score_cast import sample
from .score_color import LUMA, mapping, measure, planes
from .score_light import load_initial
from .score_review import write
from .score_rollout import load


def replay(src, who, index, at, pcm, warm):
    sides = [
        np.concatenate([sample(src, index, who, arm, i) for i in range(at, at + 6)])
        for arm in program.ARMS
    ]
    # Changes in full-frame luma are defined even if landmark detection
    # fails. Use the registered face for the separate numeric report.
    target = float(warm.mean((0, 1)) @ LUMA)
    change = [abs(y.mean((1, 2)) @ LUMA - target).round(4).tolist() for y in sides]
    movie = np.concatenate(sides, axis=2)
    start = at * 32
    name = f"ten-{who}-{at}"
    local = ROOT / "excerpt.pcm"
    piece = pcm[start * program.FS : (start + len(movie)) * program.FS]
    if len(piece) != 192 * program.FS:
        raise ValueError("Missing audio")
    piece.tofile(local)
    try:
        count = write(ROOT / (name + ".mp4"), movie, {"offset": start}, local)
    finally:
        local.unlink()
    score.append(
        "segments.jsonl",
        {
            "name": name,
            "methods": list(program.ARMS),
            "ticks": len(movie),
            "frames": count,
            "offset": start,
            "stress": True,
            "change": change,
        },
    )


def paired(src, who, mesh):
    p = json.loads((src / "protocol.json").read_text())
    (guard,) = score.rows(src / "guards.jsonl")
    warm = load_initial(src, who, guard["initial"])
    base = planes(mapping(mesh, warm), warm)
    pcm = np.fromfile(src / "recorded.pcm", dtype="<i2")
    if (
        program.signature(pcm) != p["pcm"]
        or p["portraits"] != [who]
        or guard["portrait"] != who
    ):
        raise ValueError("Unexpected clock or source")
    data = score.rows(src / "blocks.jsonl")
    index = {(r["portrait"], r["method"], r["i"]): r for r in data}
    n = len(program.ARMS) * program.BLOCKS
    if (
        len(data) != n
        or len(index) != n
        or json.loads((src / "complete.json").read_text())["n"] != n
    ):
        raise ValueError("Missing blocks")
    for i in range(program.BLOCKS):
        clips = [
            load(src, f"{who}-{arm}-{i}", index[who, arm, i]["sha"])[::4]
            for arm in program.ARMS
        ]
        for k, (base_frame, frame) in enumerate(zip(*clips, strict=True)):
            try:
                transform = mapping(mesh, base_frame)
            except ValueError:
                transform = None
            for arm, rgb in zip(program.ARMS, [base_frame, frame], strict=True):
                metrics = (
                    {} if transform is None else measure(base, planes(transform, rgb))
                )
                score.append(
                    "paired.jsonl",
                    {
                        "key": who,
                        "method": arm,
                        "i": 2 * i + k,
                        "seen": bool(metrics),
                        "visible": bool(program.keep(32 * i + 16 * k)[0]),
                        "same": bool(np.array_equal(rgb, base_frame)),
                        **metrics,
                    },
                )
    for at in program.CLIPS:
        replay(src, who, index, at, pcm, warm)
    return p["pcm"]


def main():
    cv2.setNumThreads(1)
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, refine_landmarks=True
    ) as mesh:
        versions = [
            paired(ROOT.parent / job, who, mesh)
            for job, who in (("steady", "call02"), ("steady2", "call07"))
        ]
    if len(set(versions)) != 1:
        raise ValueError("Use the same mixture for each session")
    (ROOT / "complete.json").write_text(
        json.dumps(
            {
                "rows": 2 * len(program.ARMS) * program.BLOCKS * 2,
                "pairs": 2 * len(program.CLIPS),
                "release": False,
            }
        )
    )


if __name__ == "__main__":
    main()
