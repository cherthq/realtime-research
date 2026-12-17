"""Pinned SyncNet feature distances on H.264 loopback with publication holds.

The offset sign is video minus audio. Signed lag zero alone is not proof of
shared content. Report the matched unshifted distance, sensitivity to known
delays, and the wrong-time control. This is not the official LSE-C/D protocol.
"""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from phase3 import score_phonetic
from phase4.long_sync import holds

from .comparison import Movie
from .intervals import write
from .sequence import SOURCES


def sections(mixed):
    yield "all", 0, 768
    if not mixed:
        yield "before", 0, 256
        yield "after", 384, 768
        return
    offset = 0
    for i, gap in enumerate(SOURCES, 1):
        offset += gap
        yield f"voice{i}", offset, offset + 160
        offset += 160


def effects(a, v, g, mixed):
    if not (len(a) == len(v) == len(g) == 764):
        raise ValueError("Incorrect analysis duration")
    for label, start, end in sections(mixed):
        h = slice(start, end - 4)
        for delta in (-3, 0, 3, 73):
            test = np.roll(v[h], delta, axis=0) if delta == 73 else v[h]
            s = score_phonetic.score_curve(
                a[h], test, g[h], delay=0 if delta == 73 else delta
            )
            yield {"section": label, "injected": delta * 40, **s}


def score_one(who, models, net, mesh, root):
    from phase4.face_score import load_pair

    track = None
    for name in models:
        movie = Movie(root, who, name)
        if movie.blocks != 24:
            raise ValueError("Require all 768 ticks")
        if track is None:
            track = movie.pcm
            with TemporaryDirectory(dir=root) as tmp:
                test = Path(tmp) / "source.pcm"
                track.tofile(test)
                a, g = score_phonetic.speech(net, test, 768)
        if not np.array_equal(track, movie.pcm):
            raise ValueError("Audio mismatch")
        table = {(who, movie.method, i): r for i, r in movie.index.items()}
        clip = np.empty((768, 384, 512, 3), np.uint8)
        total = 0
        for i in range(0, 24, 2):
            images, sz = load_pair(movie.src, who, table, i, (movie.method,))
            total += sz[movie.method]
            clip[32 * i : 32 * (i + 2)] = images["coded", movie.method]
        y = score_phonetic.vision(mesh, net, clip[holds()])
        for z in effects(a, y, g, movie.mixed):
            yield {"key": who, "arm": name, "bytes": total, **z}
        print(who, name, total, flush=True)


def group(task):
    import cv2
    import mediapipe as mp
    from inputs import ROOT

    cv2.setNumThreads(1)
    net = score_phonetic.setup()
    people, models = task
    rows = []
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1
    ) as detector:
        for name in people:
            rows.extend(score_one(name, models, net, detector, ROOT))
    return rows


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--portraits", default="call02,call07")
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    people = args.portraits.split(",")
    if (
        not 1 <= args.jobs <= min(5, len(people))
        or len(people) != len(set(people))
        or len(set(args.models)) != len(args.models)
    ):
        raise ValueError("Invalid pairing")
    with get_context("spawn").Pool(args.jobs) as pool:
        rows = pool.map(
            group, [(people[i :: args.jobs], args.models) for i in range(args.jobs)]
        )
    items = sorted(
        [z for batch in rows for z in batch],
        key=lambda r: (r["key"], r["arm"], r["section"], r["injected"]),
    )
    write(ROOT / "alignment.csv", items)
    (ROOT / "complete.json").write_text(
        json.dumps({"rows": len(items), "people": len(people)})
    )


if __name__ == "__main__":
    main()
