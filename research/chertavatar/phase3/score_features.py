"""Offline appearance check using a fixed crop and a pinned small DINOv2.

Images and features never leave the scorer. The only saved products are
cosine similarities. This is neither biometric identification nor an
official VBench evaluation. Use in conjunction with the motion checks.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import score
from inputs import ROOT, digest

from .axis_design import CONFIRM
from .score_rollout import load

CHECKS = {
    "config.json": "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d",
    "model.safetensors": "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
}


def crop(frame, region):
    if frame.shape != (384, 512, 3) or frame.dtype != np.uint8:
        raise ValueError("Expected RGB at native 512 geometry")
    x, y, w = map(int, region)
    width = min(384, 3 * w)
    if not (40 <= width <= 384):
        raise ValueError("Missing or invalid reference landmark")
    left = min(max(x - width // 2, 0), 512 - width)
    top = min(max(y + w // 4 - width // 2, 0), 384 - width)
    return cv2.resize(
        frame[top : top + width, left : left + width],
        (224, 224),
        interpolation=cv2.INTER_CUBIC,
    )


def encoder():
    location = Path(os.environ["CHERT_DINO"])
    if any(digest(location / k) != h for k, h in CHECKS.items()):
        raise ValueError("Use the pinned DINOv2-S/14 files")
    if os.environ.get("CHERT_TORCH_PACKAGES"):
        sys.path.append(os.environ["CHERT_TORCH_PACKAGES"])
    import torch
    from transformers import Dinov2Model

    torch.set_num_threads(3)
    network = (
        Dinov2Model.from_pretrained(
            location,
            local_files_only=True,
            use_safetensors=True,
            attn_implementation="eager",
        )
        .cpu()
        .eval()
    )
    center = torch.tensor([0.485, 0.456, 0.406])
    spread = torch.tensor([0.229, 0.224, 0.225])

    @torch.inference_mode()
    def encode(images):
        x = torch.from_numpy(np.stack(images)).float().div_(255)
        x = ((x - center) / spread).permute(0, 3, 1, 2).contiguous()
        fv = network(x).pooler_output
        return torch.nn.functional.normalize(fv, dim=1).numpy()

    return encode


def reference(person, records):
    path = (
        Path(__file__).resolve().parents[3]
        / "realtime"
        / "demo-avatars"
        / (person + ".png")
    )
    if digest(path) != records[person]["sha"]:
        raise ValueError("Changed portrait")
    raw = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    return cv2.resize(raw, (512, 384), interpolation=cv2.INTER_AREA)


def evaluate(job, encode):
    folder = ROOT.parent / job
    meta = json.loads((folder / "protocol.json").read_text())
    done = json.loads((folder / "complete.json").read_text())
    data = score.rows(folder / "blocks.jsonl")
    guards = {r["portrait"]: r for r in score.rows(folder / "guards.jsonl")}
    geos = json.loads((ROOT.parent / "regions/regions.json").read_text())
    refs = {(r["portrait"], r["method"], r["i"]): r for r in data}
    if (
        len(data) != done["n"]
        or len(refs) != len(data)
        or len(refs) != len(meta["portraits"]) * len(meta["arms"]) * meta["blocks"]
    ):
        raise ValueError("Mismatched inputs")
    n = 0
    for person in meta["portraits"]:
        region = geos[person]["region"]
        warm = load(folder, person, guards[person]["initial"])[-1]
        still, initial = encode(
            [crop(reference(person, geos), region), crop(warm, region)]
        )
        for arm in meta["arms"]:
            prev = None
            for start in range(0, meta["blocks"], 4):
                buf = []
                for i in range(start, min(start + 4, meta["blocks"])):
                    row = refs[person, arm, i]
                    count = (
                        32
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
                        else 8
                    )
                    sample = load(
                        folder, f"{person}-{arm}-{i}", row["sha"], count=count
                    )
                    buf.extend(crop(frame, region) for frame in sample[:: count // 2])
                for k, v in enumerate(encode(buf)):
                    score.append(
                        "similarity.jsonl",
                        {
                            "key": person,
                            "method": arm,
                            "i": start * 2 + k,
                            "source": float(v @ still),
                            "initial": float(v @ initial),
                            "previous": None if prev is None else float(v @ prev),
                        },
                    )
                    n += 1
                    prev = v
            print(person, arm, n, flush=True)
    (ROOT / "complete.json").write_text(
        json.dumps({"rows": n, "stride": 16, "weights": CHECKS})
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser()
    p.add_argument(
        "job",
        choices=[
            "face",
            "field",
            "polish",
            "reprior",
            "reprior2",
            *CONFIRM,
            "readv",
            "prior",
            "feedback",
            "linked",
            "highcast",
            "steady",
            "steady2",
            "track",
            "longface",
            "marathon",
            "rest",
            "resttest",
            "listener",
            "listener2",
            "watch",
            "watch2",
            "depth",
            "depth2",
            "spectrum",
            "aimrest",
            "transfer10",
            "rollgate",
            "guardseed",
            "lineage2",
            "lineage4",
            "quiet10",
            "restseed",
            "aimrest2",
            "view",
            "viewtest",
            "anchor",
        ],
    )
    evaluate(p.parse_args().job, encoder())
