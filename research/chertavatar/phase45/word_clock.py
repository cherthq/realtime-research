"""Independent check of the 80 supplied external audio intervals."""

import argparse
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .external import pcm, FS
from .external_read import read, samples
from .intervals import write

ERR = {"Insufficient face coverage", "Face too small", "Insufficient voiced support"}


def bounds(item, start, end):
    """The fixture retains 20 ticks around every voice. Use 15 for scoring."""
    a, b = start // FS - 15, (end + FS - 1) // FS + 15
    if not 0 <= a < b < item["frames"] or not start < end:
        raise ValueError("Clip lacks required context")
    return a, b


def display(a, b):
    ticks = np.arange(a, b)
    index = ticks - ((89 + ticks) % 25 == 24).astype(int)
    if index.min() < 0:
        raise ValueError("Cannot hold a missing first frame")
    return index


def clipped(mask, tick, start, end):
    center = (tick + np.arange(len(mask)) + 2) * FS + FS // 2
    return mask & (center >= start) & (center < end)


def measure(net, mesh, path, track, frames, item, interval):
    from phase3 import score_phonetic as syn

    a, b = bounds(item, *interval)
    rgb = np.stack([frames[pos] for pos in display(a, b)])
    track[a * FS : (b + 1) * FS].tofile(path)
    audio, g = syn.speech(net, path, b - a)
    g = clipped(g, a, *interval)
    try:
        x = syn.vision(mesh, net, rgb)
        zero = syn.score_curve(audio, x, g)
    except ValueError as problem:
        if str(problem) not in ERR:
            raise
        return dict(
            status=str(problem),
            windows=0,
            lag_ms="",
            distance="",
            separation="",
            early="",
            late="",
            wrong="",
            best="",
        )
    wrong = syn.score_curve(audio, np.roll(x, len(x) // 2, axis=0), g)
    low = syn.score_curve(audio, x, g, delay=-3)
    high = syn.score_curve(audio, x, g, delay=3)
    if {m["windows"] for m in (zero, wrong, low, high)} != {zero["windows"]}:
        raise ValueError("Inconsistent support")
    return dict(
        status="ok",
        **zero,
        early=low["lag_ms"],
        late=high["lag_ms"],
        wrong=wrong["distance"],
    )


def group(request):
    import cv2
    import mediapipe as mp
    from inputs import ROOT
    from phase3 import score_phonetic as syn

    name, index, count = request
    cv2.setNumThreads(1)
    src = ROOT.parent / name
    net = syn.setup()
    result = []
    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1
        ) as mesh,
        TemporaryDirectory(dir=ROOT) as tmp,
    ):
        for i, (asset, item, blocks) in enumerate(read(src)):
            if i % count != index:
                continue
            track = pcm(asset, item)
            required = set()
            for span in item["spans"]:
                required.update(display(*bounds(item, *span)))
            frames = {
                k: v.copy()
                for k, v in samples(src, item, blocks, True)
                if k in required
            }
            if frames.keys() != required:
                raise ValueError("Missing a scheduled visual position")
            for j, (start, stop) in enumerate(item["spans"]):
                reading = measure(
                    net,
                    mesh,
                    Path(tmp) / "source.pcm",
                    track,
                    frames,
                    item,
                    (start, stop),
                )
                result.append(
                    dict(
                        key=item["key"],
                        clip=j,
                        start=start,
                        stop=stop,
                        job=name,
                        **reading,
                    )
                )
            print(name, item["key"], len(result), flush=True)
    return result


def main():
    import json
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("job")
    p.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    a = p.parse_args()
    requests = [(a.job, i, a.workers) for i in range(a.workers)]
    with get_context("spawn").Pool(a.workers) as pool:
        rows = [x for result in pool.map(group, requests) for x in result]
    if len(rows) != 80 or len({(r["key"], r["clip"]) for r in rows}) != 80:
        raise ValueError("Need all voice excerpts")
    write(ROOT / "words.csv", sorted(rows, key=lambda r: (r["key"], r["clip"])))
    (ROOT / "complete.json").write_text(
        json.dumps(
            dict(
                job=a.job,
                clips=len(rows),
                scored=sum(r["status"] == "ok" for r in rows),
            )
        )
    )


if __name__ == "__main__":
    main()
