"""Conservative color correction at every publishable tick before/after H.264."""

import argparse
import json
import os
import sys

import cv2
import mediapipe as mp
import numpy as np
import score
from inputs import ROOT, digest

from . import cadence
from .score_color import LUMA, mapping, measure, planes
from .score_light import load, load_initial
from .score_review import write

if os.environ.get("CHERT_TORCH_PACKAGES"):
    sys.path.append(os.environ["CHERT_TORCH_PACKAGES"])

METHODS = ("balance", "cast5")
SNAPS = (0, 108, 174, 234)


def roundtrip(frames):
    from phase2.codec_probe import decoded

    if frames.shape != (64, 384, 512, 3):
        raise ValueError("Expect one prediction group")
    state = None
    packets = []
    for t in range(0, 64, 16):
        data, state = cadence.packet(frames[t : t + 16], t, state, span=4)
        packets.append(data)
    bitstream = b"".join(packets)
    rgb = np.stack(list(decoded(bitstream)))
    if state is not None or rgb.shape != frames.shape:
        raise ValueError("H.264 group failed to terminate")
    return rgb, len(bitstream)


def sample(folder, index, who, method, i):
    record = index[who, method, i]
    clip = load(folder, record["full_sha"], 32)
    if score.sha(clip[::4]) != record["sha"]:
        raise ValueError("Different sparse and full-rate clips")
    return clip


def excerpt(folder, index, who, t, pcm, mesh, guard):
    frames = np.concatenate(
        [
            np.concatenate(
                [sample(folder, index, who, arm, i) for i in range(t, t + 6)]
            )
            for arm in METHODS
        ],
        axis=2,
    )
    warm = load_initial(folder, who, guard["initial"])
    base = planes(mapping(mesh, warm), warm)
    lines = [[], []]
    for frame in frames:
        transform = mapping(mesh, np.ascontiguousarray(frame[:, :512]))
        for side in (0, 1):
            colors = planes(transform, frame[:, side * 512 : side * 512 + 512])
            lines[side].append(round(measure(base, colors)["chroma"], 4))
    local = ROOT / "excerpt.pcm"
    piece = pcm[t * 32 * 1920 : (t + 6) * 32 * 1920]
    if len(piece) != len(frames) * 1920:
        raise ValueError("Invalid excerpt")
    piece.tofile(local)
    name = f"color-{who}-{t}"
    try:
        n = write(ROOT / f"{name}.mp4", frames, {"offset": t * 32}, local)
    finally:
        local.unlink()
    score.append(
        "segments.jsonl",
        {
            "name": name,
            "frames": n,
            "offset": 32 * t,
            "ticks": len(frames),
            "methods": list(METHODS),
            "change": lines,
            "pause": [0, len(frames) / 25] if t == 108 else None,
            "stress": False,
        },
    )


def measure_one(folder, person, n, guard, index, mesh, delivered):
    import torch

    from .photometry import TintGuard

    start = load_initial(folder, person, guard["initial"])
    base = planes(mapping(mesh, start), start)
    protect = TintGuard(torch.from_numpy(start[None].copy()))
    pairs = {(m, w): [] for m in METHODS for w in (0, 4)}
    previous = {}
    bytes_sent = dict.fromkeys(METHODS, 0)
    for i in range(0, n, 2):
        source = np.concatenate(
            [sample(folder, index, person, "balance", j) for j in (i, i + 1)]
        )
        if delivered:
            changed = np.concatenate(
                [sample(folder, index, person, "cast5", j) for j in (i, i + 1)]
            )
            for j in [i, i + 1]:
                a, b = (index[person, m, j] for m in METHODS)
                if any(a[v] != b[v] for v in ("noise", "latent", "silence")):
                    raise ValueError("Denoising changed")
        else:
            changed = protect(torch.from_numpy(source)).numpy()
        block = {("balance", 0): source, ("cast5", 0): changed}
        for m in METHODS:
            out, size = roundtrip(block[m, 0])
            block[m, 4] = out
            bytes_sent[m] += size
        for j in range(64):
            tick = i * 32 + j
            if (tick + 89) % 25 == 24:
                continue
            affine = mapping(mesh, source[j])
            for key, data in block.items():
                cells = planes(affine, data[j])
                info = measure(base, cells)
                if key in previous:
                    last, old = previous[key]
                    d = (cells - old) / (tick - last)
                    info["step"] = float(
                        np.median(np.linalg.norm(d - (d @ LUMA)[..., None], axis=-1))
                    )
                previous[key] = tick, cells
                pairs[key].append(
                    (tick, np.array_equal(data[j], block["balance", key[1]][j]), info)
                )
    for (m, span), values in pairs.items():
        panels = {"all": values}
        if delivered:
            panels["last"] = [p for p in values if p[0] >= n * 32 - 1500]
        for panel, records in panels.items():
            stats = {
                k: np.asarray([r[k] for _, _, r in records if k in r])
                for k in ("step", "chroma", "asymmetry", "tail", "y")
            }
            score.append(
                "encoded.jsonl",
                {
                    "method": m,
                    "key": person,
                    "span": span,
                    "panel": panel,
                    "n": len(records),
                    "same": sum(int(s) for _, s, _ in records),
                    "bytes": bytes_sent[m] if span and panel == "all" else 0,
                    **{k: float(np.median(a)) for k, a in stats.items()},
                    "step95": float(np.quantile(stats["step"], 0.95)),
                    "max_step": float(stats["step"].max()),
                },
            )
    return len(pairs) * (1 + int(delivered))


def main():
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("face", "highcast", "track"))
    job = p.parse_args().job
    delivered = job == "highcast"
    folder = ROOT.parent / job
    protocol = json.loads((folder / "protocol.json").read_text())
    guards = {r["portrait"]: r for r in score.rows(folder / "guards.jsonl")}
    n = 240 if delivered else 24
    if (
        protocol["blocks"] != n
        or not protocol["retain_pairs"]
        or not protocol["use_cues"]
        or len(guards) != (1 if delivered else 8)
    ):
        raise ValueError("Unexpected paired design")
    rows = score.rows(folder / "blocks.jsonl")
    index = {(r["portrait"], r["method"], r["i"]): r for r in rows}
    if len(index) != len(rows) or len(rows) != len(guards) * len(protocol["arms"]) * n:
        raise ValueError("Missing or repeated blocks")
    if digest(folder / "recorded.pcm") != protocol["pcm"]:
        raise ValueError("Unexpected audio")
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    count = 0
    with (
        torch.inference_mode(),
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh,
    ):
        for who, guard in guards.items():
            count += measure_one(folder, who, n, guard, index, mesh, delivered)
            print(who, count, flush=True)
            if delivered:
                x = np.fromfile(folder / "recorded.pcm", dtype="<i2")
                for tick in SNAPS:
                    excerpt(folder, index, who, tick, x, mesh, guard)
    (ROOT / "complete.json").write_text(
        json.dumps({"rows": count, "pairs": len(SNAPS) if delivered else 0})
    )


if __name__ == "__main__":
    main()
