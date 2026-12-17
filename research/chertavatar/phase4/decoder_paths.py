"""Content-checked model latents for repeatable, renderer-independent diagnostics."""

import json

import fixed as f
import numpy as np
import torch

from phase3 import oracle

from .edge_trial import read, read_plan


def inputs():
    path = f.ROOT.parent / "eofit"
    spec = json.loads((path / "complete.json").read_text())
    groups, prior, _ = read_plan()
    trace = read(path / "paths.jsonl")
    if (
        spec["thermal_us"] != {"HW": 0, "SW": 0}
        or len(trace) != 8
        or {v["key"] for v in trace} != prior.keys()
    ):
        raise ValueError("Incomplete VAE trial")
    result = {}
    for row in trace:
        k = row["key"]
        _, src, rgb = prior[k]
        raw = np.load(path / (k + ".npy"), allow_pickle=False)
        if not (
            row["type"] == "torch.bfloat16"
            and row["dims"] == [1, 128, 8, 12, 16]
            and raw.shape == (12, 128, 8, 12, 32)
            and raw.dtype == np.uint8
            and f.hasharr(raw) == row["sha"]
            and row["latent"] == src["latent"]
            and row["raw"] == rgb["window"]
            and row["reference"] == src["reference"]
        ):
            raise ValueError("Missing or changed decoder inputs")
        z = torch.from_numpy(raw).view(torch.bfloat16)
        parts = [
            (part, lo, hi)
            for part, (lo, hi) in zip(z.split(1), row["intervals"], strict=True)
        ]
        if f.hasharr(oracle.concatenate(parts)) != row["latent"]:
            raise ValueError("Different committed timeline")
        result[k] = parts
    return groups, result, prior


def to_device(source, device):
    return [(z.to(device), a, b) for z, a, b in source]
