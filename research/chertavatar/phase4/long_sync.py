"""Time-sensitive alignment after encoding, with two shift and one wrong-time control.

Use only the frozen waveform and the clips already subjected to the motion
and image checks. Nothing is realigned for the zero-lag measurements.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from phase3 import score_phonetic

from . import lineage
from .trajectory import STUDIES

JOBS = (*lineage.JOBS, "rollgate", "guardseed")
SECTIONS = {"whole": (0, 768), "before": (0, 256), "after": (384, 768)}
SHIFTS = (-3, 0, 3)
PHASE = 89


def holds(length=768):
    """The dropped picture remains a 40 ms hold of the last visible picture."""
    t = np.arange(length)
    return t - ((t + PHASE) % 25 == 24).astype(int)


def estimate(audio, active, video):
    if len(audio) != 764 or len(video) != 764:
        raise ValueError("Need 30.72 seconds with five-frame analysis windows")
    for panel, (lo, hi) in SECTIONS.items():
        sel = slice(lo, hi - 4)
        a, g, v = audio[sel], active[sel], video[sel]
        for ticks in SHIFTS:
            s = score_phonetic.score_curve(a, v, g, delay=ticks)
            yield {"panel": panel, "injected": 40 * ticks, **s}
        # A non-periodic displacement within this same excerpt. Compute
        # it once, preserving the full distribution of picture embeddings.
        other = score_phonetic.score_curve(a, np.roll(v, 73, axis=0), g)
        yield {"panel": panel, "injected": 2920, **other}


def score_job(job):
    import cv2
    import mediapipe as mp
    import score
    from inputs import ROOT

    from phase3.waveform import waveform

    from .color_watch import read
    from .face_score import load_pair
    from .trajectory import roster

    src = ROOT.parent / job
    people, n, seed = roster(job)
    modes = STUDIES[job]
    x = waveform(n)
    meta = json.loads((src / "protocol.json").read_text())
    idx = read(src / "blocks.jsonl", ("portrait", "method", "i"))
    sizes = read(src.with_name(job + "-view") / "gops.jsonl", ("key", "method", "i"))
    if (
        n != 24
        or meta["seed"] != seed
        or tuple(meta["arms"]) != modes
        or meta["pcm"] != score.sha(x)
        or len(idx) != len(people) * n * len(modes)
        or len(sizes) * 2 != len(idx)
    ):
        raise ValueError("Different waveform or picture inputs")
    cv2.setNumThreads(1)
    model = score_phonetic.setup()
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        pcm = Path(folder) / "exact.pcm"
        x.tofile(pcm)
        audio, active = score_phonetic.speech(model, pcm, n * 32)
    count = 0
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1
    ) as mesh:
        for who in people:
            for method in modes:
                clip = np.empty((n * 32, 384, 512, 3), dtype=np.uint8)
                for i in range(0, n, 2):
                    coded, total = load_pair(src, who, idx, i, (method,))
                    if sizes[who, method, i]["bytes"] != total[method]:
                        raise ValueError("H264 group does not match visual analysis")
                    clip[i * 32 : (i + 2) * 32] = coded["coded", method]
                delayed = holds()
                if np.any(delayed < 0):
                    raise ValueError("No first picture")
                video = score_phonetic.vision(mesh, model, clip[delayed])
                for row in estimate(audio, active, video):
                    score.append(
                        "alignment.jsonl", {"key": who, "method": method, **row}
                    )
                    count += 1
                print(who, method, count, flush=True)
    (ROOT / "complete.json").write_text(json.dumps({"job": job, "rows": count}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=JOBS)
    score_job(p.parse_args().job)
