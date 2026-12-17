"""Apply a motion-corrected exposure measurement to the same saved RGB.

CPU only. Use the scoring environment with torch installed, or append a
matching installation without switching NumPy or importing any worker.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import score
from inputs import ROOT, digest

from .score_light import face_y, load, load_initial, luma, record

if os.environ.get("CHERT_TORCH_PACKAGES"):
    sys.path.append(os.environ["CHERT_TORCH_PACKAGES"])


def main():
    import mediapipe as mp
    import torch

    from .photometry import Bias, Register

    p = argparse.ArgumentParser()
    p.add_argument("--bias", action="store_true")
    bias = p.parse_args().bias

    src = ROOT.parent / "face"
    shots = json.loads((src / "protocol.json").read_text())
    finished = json.loads((src / "complete.json").read_text())
    if shots["blocks"] != 24 or finished["n"] != 24 * 8 * 3:
        raise ValueError("Expected all eight paired rollouts")
    geometry = json.loads((ROOT.parent / "regions/regions.json").read_text())
    index = {
        (r["portrait"], r["i"]): r
        for r in score.rows(src / "blocks.jsonl")
        if r["method"] == ("cue" if bias else "balance")
    }
    if len(index) != 192:
        raise ValueError("Missing raw clips")
    ticks = np.arange(24 * 32)
    keep = ticks[(89 + ticks) % 25 != 24]
    n = 0
    with (
        torch.inference_mode(),
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh,
    ):
        for check in score.rows(src / "guards.jsonl"):
            person = check["portrait"]
            region = geometry[person]
            portrait = (
                Path(__file__).resolve().parents[3]
                / "realtime/demo-avatars"
                / (person + ".png")
            )
            if digest(portrait) != region["sha"]:
                raise ValueError("Provided portrait changed")
            initial = load_initial(src, person, check["initial"])
            start = face_y(mesh, initial)
            mean = luma(initial)
            modes = ("level", "field") if bias else ("align", "robust")
            for mode in modes:
                args = (torch.from_numpy(initial[None]), region["region"])
                adjust = (
                    Bias(*args, spatial=mode == "field")
                    if bias
                    else Register(*args, robust=mode == "robust")
                )
                face, full = [], []
                for i in range(24):
                    r = index[person, i]
                    rgb = load(src, r["full_sha"], 32)
                    if score.sha(rgb[::4]) != r["sha"]:
                        raise ValueError("Inconsistent sparse and full frames")
                    batch = torch.from_numpy(rgb.copy())
                    result = torch.cat([adjust(v) for v in batch.chunk(2)])
                    if (result.to(torch.int16) - batch).abs().max().item() > (
                        16 if bias else 8
                    ):
                        raise ValueError("Out of bounds correction")
                    for frame in result.numpy():
                        face.append(face_y(mesh, frame) - start)
                        full.append(luma(frame) - mean)
                record(person, mode, face, keep, "faces")
                record(person, mode, full, keep, "changes")
                print(person, mode, len(keep), flush=True)
                n += 1
    (ROOT / "complete.json").write_text(json.dumps({"conditions": n}))


if __name__ == "__main__":
    main()
