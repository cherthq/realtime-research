"""Compare sparse long-rollout samples to the same unmodified start.

Motion is a wall-corrected optical flow proxy, in pixels per 160 ms.
Face correlation is appearance similarity under a three-point affine warp,
not identity recognition. Require the original 512 x 384 presentation.
"""

import json
import sys

import cv2
import mediapipe as mp
import numpy as np
import score
from inputs import ROOT
from phase1_scale_score import align
from phase1_score import Eyes

from .attentive import bearing


class OpenEyes(Eyes):
    """Reuse the face pass and omit closed eyelids from the pupil proxy."""

    def process(self, frame):
        result = super().process(frame)
        self.aperture = self.pose = None
        if result.multi_face_landmarks:
            q = result.multi_face_landmarks[0].landmark

            self.pose = bearing(*[(q[i].x * 512, q[i].y * 384) for i in (33, 263, 1)])

            def dist(a, b):
                return np.hypot((q[a].x - q[b].x) * 512, (q[a].y - q[b].y) * 384)

            self.aperture = float(
                min(
                    dist(159, 145) / max(1, dist(33, 133)),
                    dist(386, 374) / max(1, dist(362, 263)),
                )
            )
        return result

    def take(self):
        pos = self.values.pop()
        return np.asarray(pos) if pos is not None and self.aperture >= 0.12 else None


def distance(a, b):
    if a is not None and b is not None:
        return float(np.linalg.norm(a - b))
    return None


def load(src, name, key, *, count=8):
    raw = np.load(src / f"{name}.npy", allow_pickle=False)
    if (
        count not in (8, 32)
        or raw.shape != (count, 384, 512, 3)
        or score.sha(raw) != key
    ):
        raise ValueError("Samples changed")
    return raw


def luminance(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def pattern(frame):
    """Fixed corner, chosen on the stills before scoring the confirmation."""
    return frame[20:84, 414:495]


def contrast(image):
    return cv2.Laplacian(image, cv2.CV_32F, ksize=1)


def evaluate(job, mesh):
    eyes = OpenEyes(mesh)
    src = ROOT.parent / job
    meta = json.loads((src / "protocol.json").read_text())
    records = score.rows(src / "blocks.jsonl")
    n = meta["blocks"]
    if (
        len(records) != len(meta["arms"]) * len(meta["portraits"]) * n
        or len(records) != json.loads((src / "complete.json").read_text())["n"]
    ):
        raise ValueError("Missing blocks")
    guards = {r["portrait"]: r for r in score.rows(src / "guards.jsonl")}
    index = {(r["portrait"], r["method"], r["i"]): r for r in records}
    count = 0
    for who in meta["portraits"]:
        initial = load(src, who, guards[who]["initial"])[-1]
        _, baseline, _ = align(eyes, initial)
        anchor = eyes.take()
        reference_pose = eyes.pose
        if baseline is None:
            raise ValueError("No reference face")
        prev = luminance(initial)
        base_y = float(prev.mean())
        original = contrast(pattern(prev))
        bg = prev[26:117, 378:483]
        ref = baseline[7:76, 8:104].copy()
        color = initial.mean(axis=(0, 1))
        for arm in meta["arms"]:
            prev = luminance(initial)
            last = None
            for i in range(n):
                r = index[who, arm, i]
                if r["noise"] != index[who, meta["arms"][0], i]["noise"]:
                    raise ValueError("Divergent noise")
                frames = load(
                    src,
                    f"{who}-{arm}-{i}",
                    r["sha"],
                    count=32
                    if job
                    in (
                        "transfer10",
                        "quiet10",
                        "restseed",
                        "rollgate",
                        "guardseed",
                        "lineage2",
                        "lineage4",
                    )
                    else 8,
                )
                for j, rgb in enumerate(frames):
                    y = luminance(rgb)
                    gap, face, detail = align(eyes, rgb)
                    iris = eyes.take()
                    head, torso = score.shift(prev, y)
                    patch = pattern(y)
                    local = contrast(patch)
                    delta = cv2.absdiff(patch, pattern(prev))
                    prev = y
                    corr = bright = None
                    if face is not None:
                        top = face[7:76, 8:104]
                        corr = float(
                            cv2.matchTemplate(top, ref, cv2.TM_CCOEFF_NORMED)[0, 0]
                        )
                        bright = float(top.mean() - ref.mean())
                    score.append(
                        "tracks.jsonl",
                        {
                            "key": who,
                            "method": arm,
                            "i": i,
                            "j": j,
                            "silent": r["silence"],
                            "gap": gap,
                            "head": head,
                            "shoulder": torso,
                            "corr": corr,
                            "detail": detail,
                            "face_y": bright,
                            "aperture": eyes.aperture,
                            "bearing": distance(eyes.pose, reference_pose),
                            "iris_offset": distance(iris, anchor),
                            "iris_motion": distance(iris, last),
                            "light": float(y.mean() - base_y),
                            "bg": float(cv2.absdiff(y[26:117, 378:483], bg).mean()),
                            "corner_step": float(delta.mean()),
                            "corner_detail": float(np.abs(local).mean()),
                            "corner_detail_error": float(
                                cv2.absdiff(local, original).mean()
                            ),
                            "color": float(
                                np.linalg.norm(rgb.mean(axis=(0, 1)) - color)
                            ),
                            "dark": float((y < 8).mean()),
                        },
                    )
                    last = iris
                    count += 1
            print(who, arm, count, flush=True)
    return count


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, refine_landmarks=True
    ) as mesh:
        count = evaluate(sys.argv[1], mesh)
    (ROOT / "complete.json").write_text(json.dumps({"frames": count}))
