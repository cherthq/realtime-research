"""Paired RGB and decoded H.264 face observations. Only aggregate numbers are exported."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from .color_watch import read, sharpness
from .face_policy import DISPLAY, TRIALS, arms


def ticks(start):
    # One observation per four model ticks. Delay one tick if it would
    # have been dropped on the 24 fps output clock.
    for t in range(start, start + 64, 4):
        yield t + int((89 + t) % 25 == 24)


def load_pair(src, who, idx, lo, modes=DISPLAY):
    import score

    # Review generation can call load_pair without loading score_color first.
    packages = os.environ.get("CHERT_TORCH_PACKAGES")
    if packages and packages not in sys.path:
        sys.path.append(packages)
    from phase2.codec_probe import decoded
    from phase3.score_wire import encode

    images = {}
    size = {}
    for method in modes:
        blocks = []
        for i in (lo, lo + 1):
            frame = np.load(src / f"{who}-{method}-{i}.npy", allow_pickle=False)
            if (
                frame.dtype != np.uint8
                or frame.shape != (32, 384, 512, 3)
                or score.sha(frame) != idx[who, method, i]["sha"]
            ):
                raise ValueError("Full-rate movie changed")
            blocks.append(frame)
        rgb = np.concatenate(blocks)
        bits = encode(rgb, 22)
        received = np.stack(list(decoded(bits)))
        if received.shape != rgb.shape:
            raise ValueError("Coded frames missing")
        images["rgb", method] = rgb
        images["coded", method] = received
        size[method] = len(bits)
    return images, size


def score_pair(mesh, start, observed, prev, initial, *, schedule=ticks):
    import score

    from phase3.score_color import LUMA, mapping, measure, planes

    for t in schedule(start):
        group = {k: v[t - start] for k, v in observed.items()}
        trans = mapping(mesh, group["rgb", "fixed"])
        for k, y in group.items():
            face = planes(trans, y)
            change = face - prev.get(k, face)
            prev[k] = face
            uv = change - (change @ LUMA)[..., None]
            gap = score.mouth_ratio(mesh, y)
            yield {
                "panel": k[0],
                "method": k[1],
                "tick": t,
                "step": float(np.median(np.linalg.norm(uv, axis=-1))),
                "detail": sharpness(y, trans),
                "gap": gap,
                **measure(initial, face),
            }


def run(key, source, root, mesh):
    import score

    from phase3.score_color import load, mapping, planes
    from phase3.score_review import write
    from phase3.waveform import FS, waveform

    people, n, seed = TRIALS[key]
    modes = arms(key)
    if not (source / "complete.json").is_file():
        raise ValueError("Trial incomplete")
    guards = read(source / "guards.jsonl", ("portrait",))
    idx = read(source / "blocks.jsonl", ("portrait", "method", "i"))
    cfg = json.loads((source / "protocol.json").read_text())
    x = waveform(n)
    if (
        len(idx) != n * len(people) * 2
        or cfg["pcm"] != score.sha(x)
        or cfg["seed"] != seed
    ):
        raise ValueError("Different source")
    count = 0
    for who in people:
        warm = load(source, who, guards[who,]["initial"])[-1]
        base = planes(mapping(mesh, warm), warm)
        previous = {}
        video = []
        first = (n // 2 - 4) if n == 24 else (n - 10)
        for i in range(0, n, 2):
            observed, sizes = load_pair(source, who, idx, i, modes)
            if first <= i < first + 10:
                video.append(
                    np.concatenate([observed["coded", m] for m in modes], axis=2)
                )
            for m in modes:
                score.append(
                    "gops.jsonl", {"key": who, "i": i, "method": m, "bytes": sizes[m]}
                )
            for line in score_pair(mesh, i * 32, observed, previous, base):
                score.append("trace.jsonl", {"key": who, **line})
                count += 1
        name = who + "-coded"
        with tempfile.TemporaryDirectory(dir=root) as folder:
            pcm = Path(folder) / "audio.pcm"
            x[first * 32 * FS : (first + 10) * 32 * FS].tofile(pcm)
            shown = write(
                root / (name + ".mp4"),
                np.concatenate(video),
                {"offset": first * 32},
                pcm,
                cover=False,
            )
        score.append(
            "movies.jsonl",
            {"key": who, "name": name, "start": first * 32, "shown": shown},
        )
        print(key, who, count, flush=True)
    return count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trial", choices=TRIALS)
    a = p.parse_args()
    from phase3.score_color import ROOT, mp

    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, refine_landmarks=True
    ) as m:
        count = run(a.trial, ROOT.parent / a.trial, ROOT, m)
    (ROOT / "complete.json").write_text(
        json.dumps({"rows": count, "study": a.trial, "crf": 22})
    )


if __name__ == "__main__":
    main()
