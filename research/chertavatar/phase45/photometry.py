"""Measure a low-rank exposure basis from the actual portrait with a frozen VAE.

The analysis pass may read past rollouts only. A rollout at block i cannot use
its successor state or recorded brightness, which are evaluation targets here.
"""

import argparse
import json
import time

import numpy as np


def factors():
    return [
        (1.0, 1.0, 1.0),
        (0.5, 0.5, 0.5),
        (0.5, 1.0, 1.0),
        (1.0, 0.5, 1.0),
        (1.0, 1.0, 0.5),
    ]


def calibrate(b, who):
    import fixed as f
    import torch
    from ltx_pipelines.utils.media_io import load_image_conditioning

    if who not in (f"call{i:02}" for i in range(1, 11)):
        raise ValueError("Unsupported portrait")
    target = f.REPO / "realtime" / "demo-avatars" / f"{who}.png"
    pixels = load_image_conditioning(
        str(target), f.HEIGHT, f.WIDTH, b.dtype, b.device, crf=0
    )
    if pixels.shape != (1, 3, 1, 384, 512):
        raise ValueError(f"Input shape {tuple(pixels.shape)}")
    means = []
    for scale in factors():
        rgb = torch.tensor(scale, device=b.device).view(1, 3, 1, 1, 1)
        sequence = (
            ((pixels.float() + 1.0) * rgb - 1.0).to(b.dtype).repeat(1, 1, 9, 1, 1)
        )
        with torch.autocast("cuda", dtype=b.dtype):
            z = b.modules.video_encoder(sequence)
        if tuple(z.shape) != (1, 128, 2, 12, 16):
            raise ValueError(f"Unexpected temporal grid {tuple(z.shape)}")
        means.append(z[0, :, -1].float().mean((1, 2)))
    return torch.stack(means)


def directions(means, single, sham=False):
    """Per-unit loss. Fit relative to the session anchor, not a video target."""
    import torch

    if means.shape != (5, 128) or not torch.isfinite(means).all():
        raise ValueError("Bad exposure samples")
    D = 2.0 * (means[1:2] - means[:1]) if single else 2.0 * (means[2:] - means[:1])
    if sham:
        D = D.roll(17, 1)
    gram = D @ D.T
    if torch.linalg.eigvalsh(gram)[0].item() <= 1e-6:
        raise ValueError("Direction(s) too weak")
    return D, D.T @ torch.linalg.inv(gram)


def audit(src, means, length):
    """Use the exact saved state just *after* the code, offline only."""
    from .boundary import load
    from .probe import order

    records = [
        json.loads(x)
        for x in (src / "blocks.jsonl").read_text().splitlines()[: length + 1]
    ]
    if len(records) != length + 1:
        raise ValueError("No successor for audit")
    first = order(load(src, 0, records[0])["previous"][0])
    ref = first.mean((0, 1))
    light = np.median([v["light"] for v in records[:25]])
    db = {
        k: directions(means, one, rot)[1]
        for k, one, rot in (
            ("mono", True, False),
            ("color", False, False),
            ("rotated", True, True),
            ("color_rotated", False, True),
        )
    }
    radius = (first - first.mean(1, keepdim=True)).square().mean((1, 2)).sqrt().mean()
    rows = []
    for i, record in enumerate(records[:-1]):
        ticks = np.asarray(record["light"]).reshape(4, 8)
        z = order(load(src, i + 1, records[i + 1])["previous"][0])
        x = z.mean(1) - ref
        projection = {k: (x @ P).numpy() for k, P in db.items()}
        for j in range(4):
            channel = projection["color"][j]
            rows.append(
                dict(
                    source=src.name,
                    block=i,
                    code=j,
                    light=float(np.mean(ticks[j])),
                    loss=1.0 - float(np.mean(ticks[j])) / light,
                    dark=int((ticks[j] < 0.5 * light).sum()),
                    radius=float(x[j].square().mean().sqrt() / radius),
                    red=float(channel[0]),
                    green=float(channel[1]),
                    blue=float(channel[2]),
                    **{k: float(p[j].mean()) for k, p in projection.items()},
                )
            )
    return rows


def main():
    import fixed as f
    import torch
    from phase3 import thermal
    from .intervals import write

    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--who", default="call07")
    p.add_argument("--length", type=int, default=122)
    args = p.parse_args()
    if args.length < 25 or args.length > 122 or len(set(args.runs)) != len(args.runs):
        raise ValueError("Only the declared development data")
    b = f.start()
    before = thermal.sample()
    with torch.inference_mode():
        torch.cuda.synchronize()
        t = time.perf_counter()
        m = calibrate(b, args.who).cpu()
        elapsed = time.perf_counter() - t
    rows = []
    for name in args.runs:
        src = f.ROOT.parent / name
        cfg = json.loads((src / "protocol.json").read_text())
        if cfg["portrait"] != args.who or not cfg["boundaries"] or cfg["style"]:
            raise ValueError("Expected the corresponding raw reference")
        rows.extend(audit(src, m, args.length))
    thermal.verify(before, thermal.sample())
    write(f.ROOT / "probe.csv", rows)
    f.write("complete.json", dict(**vars(args), n=len(rows), startup_s=elapsed))


if __name__ == "__main__":
    main()
