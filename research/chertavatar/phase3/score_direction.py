"""Independent intervals of the four existing 25 Hz validation clips."""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
from inputs import ASSETS, ROOT, cases
from PIL import Image

from . import detail, directional

if os.environ.get("CHERT_TORCH_PACKAGES"):
    sys.path.append(os.environ["CHERT_TORCH_PACKAGES"])

START = (40, 88, 132)
CONFIRM = (14, 62, 110)
FRAMES = 9
SMALL = (400, 300)


def anchors(path, starts):
    movie = cv2.VideoCapture(str(path))
    expected = {0, *(t + i for t in starts for i in range(FRAMES))}
    data = {}
    try:
        if movie.get(cv2.CAP_PROP_FPS) != 25:
            raise ValueError("Expected 25Hz source")
        for tick in range(max(expected) + 1):
            ok, frame = movie.read()
            if not ok or frame.shape != (384, 512, 3):
                raise ValueError("Need the complete registered video")
            if tick in expected:
                data[tick] = cv2.cvtColor(frame[4:379, 6:506], cv2.COLOR_BGR2GRAY)
    finally:
        movie.release()
    return data


def resized(x, m):
    return np.asarray(Image.fromarray(x).resize(SMALL, m))


def degrade(target, mode, seed):
    if mode == "cubic":
        return np.stack([resized(frame, Image.Resampling.BICUBIC) for frame in target])
    if mode == "area":
        return np.stack(
            [cv2.resize(frame, SMALL, interpolation=cv2.INTER_AREA) for frame in target]
        )
    if mode != "stress":
        raise ValueError("Unknown source degradation")
    rng = np.random.default_rng(seed)
    soft = np.stack(
        [
            cv2.resize(
                cv2.GaussianBlur(frame, (5, 5), 0.65),
                SMALL,
                interpolation=cv2.INTER_LINEAR,
            )
            for frame in target
        ]
    )
    return np.rint(soft + rng.normal(0, 0.8, soft.shape)).clip(0, 255).astype(np.uint8)


def measures(ref, pred):
    import torch
    import torch.nn.functional as F

    result = pred.round().clamp(0, 255)
    if result.shape != ref.shape or len(ref) != FRAMES:
        raise ValueError("Require matching nine-frame reconstruction")
    residual = result - ref

    def high(v):
        return v - F.avg_pool2d(v, 3, 1, 1, count_include_pad=False)

    return {
        "psnr": float(10 * torch.log10(255**2 / residual.square().mean())),
        "error": float(residual.abs().mean()),
        "fine": float(high(residual).abs().mean()),
        "motion": float(torch.diff(residual, dim=0).abs().mean()),
        "edge": float(high(result).abs().mean() / high(ref).abs().mean()),
    }


def fit(frame, variance):
    import torch

    pairs = [
        (resized(frame, k), frame)
        for k in (
            Image.Resampling.BICUBIC,
            Image.Resampling.LANCZOS,
            Image.Resampling.BILINEAR,
        )
    ]
    t = time.perf_counter()
    full = torch.from_numpy(
        directional.fit(pairs, orient=True, variance=variance)
    ).float()
    elapsed = (time.perf_counter() - t) * 1000
    return {
        "cubic": torch.tensor(detail.cubic(), dtype=torch.float32),
        "mixed": torch.tensor(detail.fit(pairs), dtype=torch.float32),
        "noise": torch.tensor(detail.fit(pairs, noise_variance=1), dtype=torch.float32),
        "strength": torch.tensor(
            directional.fit(pairs, orient=False, variance=variance), dtype=torch.float32
        ),
        "oriented": full,
    }, elapsed


def predictions(x, filters, *, raw):
    import torch
    import torch.nn.functional as F

    def fixed(bank):
        p = F.pad(x[:, None], (2, 2, 2, 2), mode="replicate")
        return F.pixel_shuffle(
            F.conv2d(p, bank.reshape(25, 1, 8, 8), stride=4), 5
        ).squeeze(1)

    smooth = fixed(torch.tensor(detail.linear(), dtype=torch.float32))
    for name, w in filters.items():
        hi = directional.predict(x, w) if w.ndim == 3 else fixed(w)
        if name in ("mixed", "cubic"):
            yield name, hi
        if raw and w.ndim == 3:
            yield name + "Raw", hi
        if name != "cubic":
            yield (
                "tempo5" if name == "mixed" else name,
                torch.cat(
                    [
                        hi[:1],
                        detail.difference(
                            (hi[1:], smooth[1:]), (hi[:-1], smooth[:-1]), 0.25
                        ),
                    ]
                ),
            )


def main():
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("--clean", action="store_true")
    p.add_argument("--unseen", action="store_true")
    args = p.parse_args()
    if args.unseen and not args.clean:
        p.error("Use unregularized controls when checking other intervals")
    starts = CONFIRM if args.unseen else START

    if torch.cuda.is_available():
        raise ValueError("Use CPU evaluation only")
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    sources = {d["video_sha"]: d["source"] for d in cases()}
    if len(sources) != 4:
        raise ValueError("Require four source videos")
    output = ROOT / "reconstruction.jsonl"
    count = 0
    with output.open("x") as file, torch.inference_mode():
        for i, folder in enumerate(sources.values(), 1):
            truth = anchors(ASSETS / "continuous" / folder / "reference.mp4", starts)
            kernels, setup = fit(truth[0], 0 if args.clean else 1)
            for t in starts:
                target = np.stack([truth[t + j] for j in range(FRAMES)])
                ref = torch.tensor(target, dtype=torch.float32)
                for mode in ("area", "cubic", "stress"):
                    x = torch.tensor(
                        degrade(target, mode, 10849 + i * 1000 + t), dtype=torch.float32
                    )
                    for name, y in predictions(x, kernels, raw=args.clean):
                        entry = {
                            "case": i,
                            "tick": t,
                            "mode": mode,
                            "method": name,
                            "setup": setup,
                            **measures(ref, y),
                        }
                        print(json.dumps(entry, allow_nan=False), file=file)
                        count += 1
            print(i, count, flush=True)
    (ROOT / "complete.json").write_text(
        json.dumps(
            {"clips": list(sources), "n": count, "length": FRAMES, "starts": starts}
        )
    )


if __name__ == "__main__":
    main()
