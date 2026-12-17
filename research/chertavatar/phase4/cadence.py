"""Re-score the identical color experiment over the complete publication clock."""

import argparse
import json

import numpy as np

from .color_watch import read
from .face_policy import TRIALS, arms
from .face_score import load_pair, score_pair

PANELS = {"rgb": 0, "crf18": 18, "coded": 22, "crf28": 28}
SPANS = {"packet16": 1, "pair32": 2, "chain64": 4}
SOURCE = "upper"
SAMPLES = {
    SOURCE: ("facetrace", "facespan"),
    "newtint": ("newtint-trace", "newtint-span"),
}
PEOPLE, BLOCKS, _ = TRIALS[SOURCE]


def displayed(start):
    return [i for i in range(start, start + 64) if (i + 89) % 25 != 24]


def sample(offset):
    if offset not in range(4):
        raise ValueError("One picture per four-tick bucket")
    for left in range(0, 32 * BLOCKS, 4):
        k = left + offset
        yield k if (89 + k) % 25 != 24 else k + (-1 if offset == 3 else 1)


def packets(frames, span):
    from video_codec import _h264, dimensions

    from phase3.cadence import packet

    if len(frames) != 64 or _h264(size=dimensions(frames)).options.get("crf") != "20":
        raise ValueError("Playback encoder changed")
    chunks = []
    previous = None
    for i in range(0, 64, 16):
        payload, previous = packet(frames[i : i + 16], i, previous, span=span)
        chunks.append(payload)
    if previous is not None:
        raise ValueError("Unfinished packet group")
    return b"".join(chunks)


def all_codes(source, who, index, block, playback):
    batch, size = load_pair(source, who, index, block, arms(SOURCE))
    from phase2.codec_probe import decoded
    from phase3.score_wire import encode

    for mode in arms(SOURCE):
        codes = {"rgb": 0, **dict.fromkeys(SPANS, 20)} if playback else PANELS
        for panel, crf in codes.items():
            if panel not in ("rgb", "coded"):
                source_frames = batch["rgb", mode]
                payload = (
                    packets(source_frames, SPANS[panel])
                    if playback
                    else encode(source_frames, crf)
                )
                frames = np.stack(list(decoded(payload)))
                if frames.shape != batch["rgb", mode].shape:
                    raise ValueError("Changed frame count")
                batch[panel, mode] = frames
                length = len(payload)
            else:
                length = size[mode]  # RGB rows carry baseline codec length.
            yield panel, mode, length, batch[panel, mode]


def run(root, mesh, playback=False, trial=SOURCE):
    import score

    from phase3.score_color import load, mapping, planes

    if TRIALS[trial][:2] != (PEOPLE, BLOCKS) or arms(trial) != arms(SOURCE):
        raise ValueError("Different portraits or color arms")
    source = root.parent / trial
    guards = read(source / "guards.jsonl", ("portrait",))
    idx = read(source / "blocks.jsonl", ("portrait", "method", "i"))
    count = 0
    for who in PEOPLE:
        warm = load(source, who, guards[who,]["initial"])[-1]
        base = planes(mapping(mesh, warm), warm)
        previous = {}
        for i in range(0, BLOCKS, 2):
            batch = {}
            for panel, mode, size, frames in all_codes(source, who, idx, i, playback):
                batch[panel, mode] = frames
                score.append(
                    "lengths.jsonl",
                    {"key": who, "i": i, "panel": panel, "method": mode, "bytes": size},
                )
            for record in score_pair(
                mesh, i * 32, batch, previous, base, schedule=displayed
            ):
                score.append("measures.jsonl", {"key": who, **record})
                count += 1
        print(who, count, flush=True)
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--playback", action="store_true")
    p.add_argument("--source", choices=SAMPLES, default=SOURCE)
    a = p.parse_args()
    from phase3.score_color import ROOT, mp

    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, refine_landmarks=True
    ) as mesh:
        n = run(ROOT, mesh, a.playback, a.source)
    design = {"spans": SPANS, "crf": 20} if a.playback else {"crf": PANELS}
    (ROOT / "complete.json").write_text(
        json.dumps({"rows": n, "source": a.source, **design})
    )


if __name__ == "__main__":
    main()
