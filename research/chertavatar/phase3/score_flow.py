"""Matched, motion-compensated luminance measurements before and after H.264.

Use the very same flow field and occlusion test for paired images, estimated
on the uncompressed control alone. This is a proxy in a fixed portrait box.
It cannot distinguish every legitimate expression from a rendering error.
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

from . import cadence
from .score_light import load

if os.environ.get("CHERT_TORCH_PACKAGES"):
    sys.path.append(os.environ["CHERT_TORCH_PACKAGES"])

PAIRS = {
    "face": ("cue", "balance", "portrait"),
    "track": ("balance", "tracked"),
    "polish": ("balance", "fp32", "shrink"),
    "field": ("balance", "field", "subpixel"),
}
RES = 112


def crop(frame, region):
    x, y, d = region
    w = round(1.9 * d)
    patch = cv2.getRectSubPix(frame.astype(np.float32), (w, w), (x, y + 0.23 * d))
    return cv2.resize(patch, (RES, RES), interpolation=cv2.INTER_AREA)


def flow(a, b):
    return cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def correspondence(a, b):
    reverse = flow(b, a)
    grid = np.indices(a.shape, dtype=np.float32)[::-1].transpose(1, 2, 0) + reverse
    other = cv2.remap(flow(a, b), grid, None, cv2.INTER_LINEAR)
    mask = (grid.min(-1) >= 1) & (grid.max(-1) < RES - 2)
    mask &= np.linalg.norm(reverse + other, axis=-1) <= 1.0
    if mask.mean() < 0.5:
        raise ValueError("Unreliable flow")
    return grid, mask


def measure(before, now, grid, mask, ticks):
    reproj = cv2.remap(before, grid, None, cv2.INTER_LINEAR)
    delta = (now - reproj)[mask] / ticks
    detail = cv2.Laplacian(now, cv2.CV_32F)[mask]
    # A flat picture can score well on pixel changes. Keep detail and
    # the residual after removing the spatial mean as separate controls.
    return [
        np.mean(np.abs(delta)),
        abs(delta.mean()),
        np.mean(np.abs(delta - delta.mean())),
        np.mean(np.abs(detail)),
    ]


def describe(job, name, subject, points, total, masks):
    values = np.asarray(points, dtype=np.float64)
    row = {
        "job": job,
        "key": subject,
        "method": name[0],
        "span": name[1],
        "steps": len(values),
        "bytes": total,
        "coverage": float(np.mean(masks)),
    }
    for k, column in zip(
        ("warped", "exposure", "contrast", "detail"), values.T, strict=True
    ):
        row[k] = float(np.median(column))
        row[k + "95"] = float(np.quantile(column, 0.95))
    score.append("flow.jsonl", row)


def compare(job, folder, person, index, count, region):
    modes = PAIRS[job]
    spans = (0, 1, 4)
    cols = [(m, s) for m in modes for s in spans]
    points = {k: [] for k in cols}
    size = dict.fromkeys(cols, 0)
    last = None
    masks = []
    for i in range(0, count, 2):
        block = {}
        for m in modes:
            pair = []
            for k in (i, i + 1):
                data = index[person, m, k]
                baseline = index[person, modes[0], k]
                if any(data[v] != baseline[v] for v in ("noise", "latent", "silence")):
                    raise ValueError("Unequal underlying motion")
                raw = load(folder, data["full_sha"], 32)
                if score.sha(raw[::4]) != data["sha"]:
                    raise ValueError("Rollout changed")
                pair.append(raw)
            rgb = np.concatenate(pair)
            block[m, 0] = np.stack([cadence.plane(x) for x in rgb])
            for n in spans[1:]:
                block[m, n], sizes, _ = cadence.score(rgb, n)
                size[m, n] += sum(sizes)
        for j in range(64):
            now = i * 32 + j
            if (89 + now) % 25 == 24:
                continue
            current = {k: crop(block[k][j], region) for k in cols}
            if last is not None:
                prev, prior = last
                grid, mask = correspondence(prior[modes[0], 0], current[modes[0], 0])
                masks.append(mask.mean())
                for k in cols:
                    points[k].append(
                        measure(prior[k], current[k], grid, mask, now - prev)
                    )
            last = now, current
    for k in cols:
        describe(job, k, person, points[k], size[k], masks)
    return len(cols)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=list(PAIRS))
    job = p.parse_args().job
    cv2.setNumThreads(1)
    folder = ROOT.parent / job
    meta = json.loads((folder / "protocol.json").read_text())
    done = json.loads((folder / "complete.json").read_text())
    geometry = json.loads((ROOT.parent / "regions/regions.json").read_text())
    if not (
        meta["use_cues"]
        and meta["retain_pairs"]
        and meta["blocks"] == 24
        and len(meta["portraits"]) == 8
    ):
        raise ValueError("Require complete paired rollouts")
    index = {
        (r["portrait"], r["method"], r["i"]): r
        for r in score.rows(folder / "blocks.jsonl")
    }
    if len(index) != done["n"] or done["n"] != len(PAIRS[job]) * 192:
        raise ValueError("Missing sequence")
    n = 0
    for person in meta["portraits"]:
        ref = geometry[person]
        path = (
            Path(__file__).resolve().parents[3]
            / "realtime"
            / "demo-avatars"
            / (person + ".png")
        )
        if ref["sha"] != digest(path):
            raise ValueError("Portrait changed")
        n += compare(job, folder, person, index, 24, ref["region"])
        print(person, n, flush=True)
    (ROOT / "complete.json").write_text(json.dumps({"rows": n}))


if __name__ == "__main__":
    main()
