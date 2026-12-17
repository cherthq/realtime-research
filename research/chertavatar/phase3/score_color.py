"""Compare causal decoder color corrections on identical saved images.

Score every sixteenth tick, as in score_features. Landmark registration is
for evaluation only. Estimate one transform per raw frame and reuse it on
every variant. Evaluate color separately from luma and feature similarity.
"""

import argparse
import json
import os
import sys

import cv2
import mediapipe as mp
import numpy as np
import score
from inputs import ROOT

from .axis_design import CONFIRM
from .score_features import CHECKS, crop, encoder, reference
from .score_rollout import load

if os.environ.get("CHERT_TORCH_PACKAGES"):
    sys.path.append(os.environ["CHERT_TORCH_PACKAGES"])

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
SNAPSHOTS = (0, 76, 110, 175, 239)
METHODS = ("balance", "field", "tint16", "tint32")


def mapping(mesh, rgb):
    result = mesh.process(rgb)
    if not result.multi_face_landmarks:
        raise ValueError("Missing landmark for paired color evaluation")
    p = result.multi_face_landmarks[0].landmark
    original = np.float32([[p[i].x * 512, p[i].y * 384] for i in (33, 263, 1)])
    return cv2.getAffineTransform(original, np.float32([[24, 31], [88, 31], [56, 69]]))


def planes(affine, rgb):
    aligned = cv2.warpAffine(rgb, affine, (112, 98), flags=cv2.INTER_LINEAR)
    # Interior 88 x 72 crop. Eight-pixel cells reduce sensitivity to detail.
    return cv2.resize(
        aligned[8:80, 12:100].astype(np.float32), (11, 9), interpolation=cv2.INTER_AREA
    )


def measure(start, cells):
    d = cells - start
    y = d @ LUMA
    uv = np.linalg.norm(d - y[..., None], axis=-1)
    side = (cells[:, 0:4].mean((0, 1)) - cells[:, 7:11].mean((0, 1))) - (
        start[:, 0:4].mean((0, 1)) - start[:, 7:11].mean((0, 1))
    )
    return {
        "y": float(abs(y.mean())),
        "chroma": float(np.median(uv)),
        "tail": float(np.percentile(uv, 95)),
        "asymmetry": float(np.linalg.norm(side - side @ LUMA)),
    }


def compare(job, who, geos, mesh, encode, guarded, joint, guided):
    import torch

    from .photometry import Bias, ColorMap, Guided, Joint, TintGuard

    src = ROOT.parent / job
    data = score.rows(src / "blocks.jsonl")
    done = json.loads((src / "complete.json").read_text())
    index = {(r["method"], r["i"]): r for r in data}
    if (
        len(index) != len(data)
        or done["n"] != 720
        or len(data) != 720
        or any(r["portrait"] != who for r in data)
    ):
        raise ValueError("Incomplete five-minute comparison")
    (guard,) = score.rows(src / "guards.jsonl")
    warm = load(src, who, guard["initial"])[-1]
    region = geos[who]["region"]
    still, initial = encode([crop(reference(who, geos), region), crop(warm, region)])
    start = planes(mapping(mesh, warm), warm)
    base = torch.from_numpy(warm[None].copy())
    outputs = {
        "field": Bias(base, region, spatial=True),
        "tint16": ColorMap(base, region, reach=16),
        "tint32": ColorMap(base, region),
    }
    if guarded:
        outputs = {"cast5": TintGuard(base, size=5), "cast9": TintGuard(base, size=9)}
    if joint:
        candidate = Joint(base, region)
        outputs = {"cast5": TintGuard(base), "joint": candidate, "jointRaw": candidate}
    if guided:
        outputs = {
            "joint": Joint(base, region),
            "range64": Guided(base, region, slope=False),
            "guide": Guided(base, region, slope=True),
        }
    methods = ("balance", *outputs)
    prev = {}
    photos = []
    n = 0
    for i in range(240):
        a, b = index["cue", i], index["balance", i]
        if a["noise"] != b["noise"] or a["latent"] != b["latent"]:
            raise ValueError("Motion trajectories differ")
        raw = load(src, f"{who}-cue-{i}", a["sha"])[::4].copy()
        samples = {"balance": load(src, f"{who}-balance-{i}", b["sha"])[::4]}
        for m, head in outputs.items():
            image = (
                samples["balance"].copy()
                if guarded or guided or (joint and m != "jointRaw")
                else raw
            )
            samples[m] = head(torch.from_numpy(image)).numpy()
        crops = [crop(f, region) for frames in samples.values() for f in frames]
        fv = encode(crops).reshape(len(methods), 2, -1)
        if i in SNAPSHOTS:
            photos.append(np.hstack(crops[::2]))
        for k, frame in enumerate(raw):
            transform = mapping(mesh, frame)
            for j, m in enumerate(methods):
                cells = planes(transform, samples[m][k])
                v = fv[j, k]
                info = measure(start, cells)
                delta = cells - prev.get(m, cells)
                prev[m] = cells
                change = np.linalg.norm(delta - (delta @ LUMA)[..., None], axis=-1)
                score.append(
                    "color.jsonl",
                    {
                        "key": who,
                        "method": m,
                        "i": i * 2 + k,
                        "same": bool(
                            np.array_equal(samples[m][k], samples["balance"][k])
                        ),
                        "step": float(np.median(change)) if i + k else None,
                        "source": float(v @ still),
                        "initial": float(v @ initial),
                        **info,
                    },
                )
                n += 1
        if i % 60 == 0:
            print(job, i, n, flush=True)
    if not cv2.imwrite(
        str(ROOT / f"{who}.webp"),
        cv2.cvtColor(np.vstack(photos), cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_WEBP_QUALITY, 94],
    ):
        raise OSError("Comparison image missing")
    return n


def response(job):
    """Here each arm can move the head, so estimate its own transform."""
    path = ROOT.parent / job
    spec = json.loads((path / "protocol.json").read_text())
    done = json.loads((path / "complete.json").read_text())
    (guard,) = score.rows(path / "guards.jsonl")
    who = guard["portrait"]
    if (
        spec["blocks"] != 240
        or spec["portraits"] != [who]
        or not guard["rollback"]
        or done["n"] != (480 if job in CONFIRM else 960)
    ):
        raise ValueError("Incomplete feedback test")
    rows = score.rows(path / "blocks.jsonl")
    index = {(r["method"], r["i"]): r for r in rows}
    if len(rows) != len(index) or len(index) != done["n"]:
        raise ValueError("Duplicated feedback samples")
    warm = load(path, who, guard["initial"])[-1]
    n = 0
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, refine_landmarks=True
    ) as mesh:
        base = planes(mapping(mesh, warm), warm)
        for arm in spec["arms"]:
            prev = None
            for i in range(240):
                data = load(path, f"{who}-{arm}-{i}", index[arm, i]["sha"])
                for j, frame in enumerate(data[::4]):
                    cells = planes(mapping(mesh, frame), frame)
                    step = None
                    if prev is not None:
                        delta = cells - prev
                        uv = delta - (delta @ LUMA)[..., None]
                        step = float(np.median(np.linalg.norm(uv, axis=-1)))
                    prev = cells
                    score.append(
                        "color.jsonl",
                        dict(
                            key=who,
                            method=arm,
                            i=i * 2 + j,
                            step=step,
                            **measure(base, cells),
                        ),
                    )
                    n += 1
            print(job, who, arm, n, flush=True)
    (ROOT / "complete.json").write_text(json.dumps({"rows": n, "stride": 16}))


def main():
    import torch

    p = argparse.ArgumentParser()
    options = p.add_mutually_exclusive_group()
    options.add_argument("--response", choices=("reprior", "reprior2", *CONFIRM))
    options.add_argument("--guarded", action="store_true")
    options.add_argument("--joint", action="store_true")
    options.add_argument("--guided", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    if args.response:
        return response(args.response)
    geos = json.loads((ROOT.parent / "regions/regions.json").read_text())
    encode = encoder()
    with (
        torch.inference_mode(),
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh,
    ):
        n = sum(
            compare(job, who, geos, mesh, encode, args.guarded, args.joint, args.guided)
            for job, who in (("longface", "call02"), ("marathon", "call07"))
        )
    (ROOT / "complete.json").write_text(
        json.dumps({"rows": n, "stride": 16, "weights": CHECKS})
    )


if __name__ == "__main__":
    main()
