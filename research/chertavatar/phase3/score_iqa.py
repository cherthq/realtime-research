"""Sparse, no-reference technical image quality on rendered (uncoded) frames.

One score per complete picture. Resize on a common grid. No face crops,
generated targets, language prompts, inference GPU or network are needed.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

SHA = "e95806b9eae5f3814c410f574ba8e552362bd5bc63d758ed5b97860f5d6185aa"
PANELS = {
    "check": ("final", "refine", "panel"),
    "output": ("polish",),
    "filter": ("texture",),
    "light": ("face", "track", "field"),
    "time": ("longface", "marathon", "highcast"),
    "scale": ("stack", "wide5"),
    "sizes": ("wide6", "ceiling"),
    "motion": ("sinkpair", "lips", "voicehold"),
    "long": ("steady", "steady2"),
    "idle": ("rest", "view", "listener", "listener2"),
}
GROUPS = {**PANELS, "spectrum": ("spectrum",)}
CROPS = {
    "final",
    "refine",
    "texture",
    "panel",
    "stack",
    "wide5",
    "wide6",
    "ceiling",
    "sinkpair",
    "lips",
    "voicehold",
}


def verify(path, digest, *, paper_grid=False):
    frames = np.load(path, allow_pickle=False, mmap_mode="r")
    shapes = (
        ((512, 768, 3),)
        if paper_grid
        else ((384, 512, 3), (480, 640, 3), (576, 768, 3))
    )
    if (
        frames.dtype != np.uint8
        or frames.shape[1:] not in shapes
        or hashlib.sha256(frames).hexdigest() != digest
    ):
        raise ValueError("Changed frame sequence")
    return frames


def samples(n, start):
    keep = np.flatnonzero((np.arange(n) + start) % 25 != 24)
    if len(keep) < 8:
        raise ValueError("Require eight distinct displayed frames")
    return keep[np.rint(np.linspace(0, len(keep) - 1, 8)).astype(int)]


def indices(total):
    if total == 24:
        intervals = [("all", 0, 24)]
    elif total == 48:
        intervals = [("enter", 4, 18), ("late", 18, 44), ("restart", 44, 48)]
    elif total == 240:
        intervals = [("early", 0, 47), ("idle", 80, 120), ("end", 193, 240)]
    elif total == 469:
        intervals = [("early", 0, 47), ("middle", 211, 258), ("end", 422, 469)]
    else:
        raise ValueError("No preregistered interval")
    for name, a, b in intervals:
        # Each retained rollout sample represents one of 32 model ticks.
        # Exclude the one tick per second omitted by the display schedule.
        ticks = np.arange(a * 8, b * 8)
        visible = ticks[(ticks * 4 + (76 * 32 if total == 48 else 0) + 89) % 25 != 24]
        yield name, visible[np.rint(np.linspace(0, len(visible) - 1, 16)).astype(int)]


def recorded(path, job):
    done = json.loads((path / "complete.json").read_text())
    if done["thermal_us"] != {"SW": 0, "HW": 0}:
        raise ValueError("Thermal event")
    if job in CROPS:
        clips = [json.loads(x) for x in (path / "clips.jsonl").read_text().splitlines()]
        if len(clips) != done["clips"]:
            raise ValueError("Partial recording")
        for c in clips:
            data = verify(path / (c["digest"] + ".npy"), c["digest"])
            idx = samples(len(data), 89 + c["offset"])
            label = {
                "method": c["method"],
                "key": c["key"],
                "panel": "clip",
                "shift": c["shift"],
            }
            yield label, data[idx]
    else:
        spec = json.loads((path / "protocol.json").read_text())
        records = {
            (r["portrait"], r["method"], r["i"]): r
            for line in (path / "blocks.jsonl").read_text().splitlines()
            if (r := json.loads(line))
        }
        if (
            len(records) != done["n"]
            or done["n"] != len(spec["arms"]) * len(spec["portraits"]) * spec["blocks"]
        ):
            raise ValueError("Incomplete rollouts")
        for who in spec["portraits"]:
            for arm in spec["arms"]:
                for name, ticks in indices(spec["blocks"]):
                    frames = []
                    for tick in ticks:
                        i, j = divmod(int(tick), 8)
                        item = records[who, arm, i]
                        data = verify(path / f"{who}-{arm}-{i}.npy", item["sha"])
                        if len(data) != 8:
                            raise ValueError("Rollout samples changed")
                        frames.append(data[j].copy())
                    yield (
                        {"method": arm, "key": who, "panel": name, "shift": 0},
                        np.stack(frames),
                    )


def quality(rows, model):
    import torch
    from torch.nn.functional import interpolate

    x = torch.from_numpy(rows).permute(0, 3, 1, 2).float().div_(255)
    with torch.inference_mode():
        for size in (512, 640):
            if size == 640 and len(rows) > 8:
                continue
            if size == x.size(3):
                z = x
            elif size == 512:
                z = interpolate(
                    x,
                    size=(384, 512),
                    mode="bilinear",
                    align_corners=False,
                    antialias=False,
                )
            else:
                z = interpolate(
                    x, size=(480, 640), mode="bicubic", align_corners=False
                ).clamp_(0, 1)
            values = torch.cat([model(q).reshape(-1) for q in z.split(4)]).numpy()
            if values.size != len(rows) or not np.isfinite(values).all():
                raise ValueError("Incomplete technical scores")
            yield {
                "width": size,
                "n": len(rows),
                "mean": float(values.mean()),
                "minimum": float(values.min()),
                "spread": float(values.std()),
            }


def evaluator():
    import importlib.metadata

    import torch
    from inputs import digest
    from pyiqa.archs.musiq_arch import MUSIQ

    model_path = Path(os.environ["CHERT_MUSIQ"])
    if (
        torch.cuda.is_available()
        or digest(model_path) != SHA
        or importlib.metadata.version("pyiqa") != "0.1.17"
    ):
        raise RuntimeError("Require the pinned KonIQ scorer on CPU")
    net = MUSIQ(pretrained=False)
    net.load_state_dict(
        torch.load(model_path, weights_only=True, map_location="cpu"), strict=True
    )
    return net.eval()


def main(name):
    import torch
    from inputs import ROOT

    net = evaluator()
    count = 0
    with (ROOT / "technical.jsonl").open("x") as stream:
        for job in GROUPS[name]:
            for meta, pictures in recorded(ROOT.parent / job, job):
                for result in quality(pictures, net):
                    print(
                        json.dumps(dict(job=job, **meta, **result), allow_nan=False),
                        file=stream,
                        flush=True,
                    )
                    count += 1
                    if count % 20 == 0:
                        print(job, count, flush=True)
    (ROOT / "complete.json").write_text(
        json.dumps(
            {
                "rows": count,
                "jobs": GROUPS[name],
                "weights": SHA,
                "torch": torch.__version__,
                "threads": torch.get_num_threads(),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=sorted(GROUPS))
    main(parser.parse_args().group)
