"""Known-target display test, separate from rendering and preference."""

import argparse
import hashlib
import json
import os
import sys
from functools import lru_cache

import numpy as np

from .receiver import codec_fit

METHODS = ("pillow", "lanczos", "cubic", "bounded", "coded", "rate")


def resize(x, k, size=(640, 480)):
    from PIL import Image

    return np.stack([np.asarray(Image.fromarray(frame).resize(size, k)) for frame in x])


def score(y, target):
    """Luminance and structural recovery on actual displayed samples."""
    import torch
    from torch.nn.functional import avg_pool2d

    if y.shape != target.shape or y.shape[1:] != (480, 640, 3) or len(y) < 2:
        raise ValueError("Expected aligned RGB sequence")

    def luma(v):
        x = torch.from_numpy(v).float()
        return (x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114).unsqueeze(1)

    def avg(x):
        return avg_pool2d(x, 8, stride=8)

    def psnr(x):
        return 10 * np.log10(255**2 / max(x.square().mean().item(), 1e-10))

    x, b = luma(y), luma(target)
    e = x - b
    a, c = avg(x), avg(b)
    u, v = (
        (avg(x.square()) - a.square()).clamp_min(0),
        (avg(b.square()) - c.square()).clamp_min(0),
    )
    uv = avg(x * b) - a * c
    c1, c2 = (255 * 0.01) ** 2, (255 * 0.03) ** 2
    ssim = (
        (
            (2 * a * c + c1)
            * (2 * uv + c2)
            / ((a.square() + c.square() + c1) * (u + v + c2))
        )
        .mean()
        .item()
    )
    detail = sum(e.diff(dim=k).abs().mean().item() for k in [2, 3]) * 0.5
    return {
        "psnr": float(psnr(e)),
        "center": float(psnr(e[:, :, 80:400, 160:480])),
        "structural": ssim,
        "detail_error": detail,
        "time_error": e.diff(dim=0).abs().mean().item(),
    }


def render(name, x, who, crf):
    import torch
    from PIL import Image

    from phase3.score_output import layer

    if name in ("pillow", "lanczos"):
        return resize(
            x,
            Image.Resampling.BICUBIC if name == "pillow" else Image.Resampling.LANCZOS,
        )
    op = (
        cache(who, crf if name == "rate" else 20)
        if name in ("coded", "rate")
        else layer(name, who)
    )
    return np.concatenate(
        [op(torch.from_numpy(x[j : j + 8])).numpy() for j in range(0, len(x), 8)]
    )


@lru_cache(4)
def cache(who, crf):
    return codec_fit(who, crf)


def save(root, key, seq):
    """Private lossless sample for paired review. Never included in numeric export."""
    from PIL import Image

    collage = np.concatenate(
        [np.concatenate(seq[j : j + 2], axis=1) for j in range(0, len(seq), 2)]
    )
    Image.fromarray(collage).save(root / (key + ".webp"), lossless=True, method=2)


def run(root):
    from PIL import Image

    from phase3.score_output import sessions
    from phase3.score_wire import START, encode, pairs

    from .keyframe import verify

    n = 0
    with (root / "reconstruct.jsonl").open("x") as file:
        for row, _, target in pairs(False, "joint"):
            visible = (np.arange(len(target)) + START + row["offset"]) % 25 != 24
            ref = target[visible]
            for kind in ("bicubic", "box"):
                filt = (
                    Image.Resampling.BICUBIC
                    if kind == "bicubic"
                    else Image.Resampling.BOX
                )
                down = resize(target, filt, (512, 384))
                for crf in (20, 30):
                    bits = encode(down, crf)
                    img, ok = verify(bits, len(target), "base")
                    if not ok:
                        raise ValueError("Reset failed")
                    low = img[visible]
                    outputs = {}
                    for m in METHODS:
                        if m == "rate" and crf == 20:
                            continue
                        y = render(m, low, row["portrait"], crf)
                        sample = len(y) // 2
                        outputs[m] = y[sample].copy()
                        values = {
                            "key": row["key"],
                            "shift": row["shift"],
                            "kernel": kind,
                            "crf": crf,
                            "method": m,
                            "frames": len(y),
                            "bytes": len(bits),
                            "signature": hashlib.sha256(bits).hexdigest(),
                            **score(y, ref),
                        }
                        for label in (
                            (m, "rate") if m == "coded" and crf == 20 else (m,)
                        ):
                            print(
                                json.dumps(dict(values, method=label), allow_nan=False),
                                file=file,
                            )
                            n += 1
                    if (
                        row["shift"] == 16
                        and row["key"].startswith("case-2-")
                        and kind == "bicubic"
                    ):
                        save(
                            root,
                            "ref-" + row["key"] + "-" + str(crf),
                            [
                                ref[sample],
                                outputs["pillow"],
                                outputs["lanczos"],
                                outputs["cubic"],
                                outputs["bounded"],
                                outputs["coded"],
                            ],
                        )
            print(n, row["key"], row["shift"], flush=True)
            file.flush()

    # These 512 videos are direct renders. There is no aligned high-res target.
    for row, inputs, _ in sessions():
        bits = encode(inputs, 20)
        x, ok = verify(bits, len(inputs), "base")
        if not ok:
            raise ValueError("Invalid portrait GOPs")
        image = x[97:98].copy()
        save(
            root,
            "live-" + row["key"],
            [
                render(k, image, row["portrait"], 20)[0]
                for k in ("pillow", "lanczos", "bounded", "coded")
            ],
        )
    return n


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    if os.environ.get("CHERT_TORCH_PACKAGES"):
        sys.path.append(os.environ["CHERT_TORCH_PACKAGES"])
    import av
    import torch
    from inputs import ROOT

    torch.set_num_threads(3)
    with torch.inference_mode():
        n = run(ROOT)
    (ROOT / "complete.json").write_text(
        json.dumps({"rows": n, "codec": av.__version__, "device": "cpu"})
    )


if __name__ == "__main__":
    main()
