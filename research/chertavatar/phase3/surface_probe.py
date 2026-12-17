"""Score a one-image readout on controlled motion and on unseen poses.

CPU-only reconstruction test for the pinned autoencoder. The third target
is a previously rendered clip, not a second natural video of this person.
No calibration uses any frame of the evaluation targets.
"""

import json
import time

import torch
import torch.nn.functional as F
from inputs import ROOT, digest
from ltx_pipelines.utils.media_io import load_image_conditioning
from ltx_pipelines.utils.model_ledger import ModelLedger

from . import surface
from .score_iqa import verify

FRAMES = 9
PEOPLE = (
    "call03",
    "call04",
    "call06",
    "call09",
    "call02",
    "call07",
    "call08",
    "call10",
)


def trace(decoder, z):
    outputs = []

    def observe(module, args, x):
        outputs.append(x)

    with decoder.conv_norm_out.register_forward_hook(observe):
        video = decoder(z)
    (features,) = outputs
    if features.shape[2] != video.shape[2]:
        raise ValueError("Decoder time mismatch")
    return video, features


def motion(px):
    # Intentionally off the 4 x 4 subpixel lattice. Stay inside the image
    # for the center crop that goes into the quality scores.
    t = torch.arange(FRAMES, device=px.device)
    z = 0.98 - 0.02 * t / (FRAMES - 1)
    dx = (1.5 * t - 6.25) / (px.size(-1) / 2)
    dy = (3.25 - 0.75 * t) / (px.size(-2) / 2)
    w = t * 0
    a = torch.stack([z, w, dx, w, z, dy], -1).view(-1, 2, 3)
    data = px[0].transpose(0, 1).expand(FRAMES, -1, -1, -1).float()
    grid = F.affine_grid(a, data.shape, align_corners=False)
    values = F.grid_sample(
        data, grid, mode="bicubic", padding_mode="reflection", align_corners=False
    )
    return values.transpose(0, 1).unsqueeze(0).clamp_(-1, 1).to(px.dtype)


def targets(job):
    rows = [json.loads(r) for r in (job / "blocks.jsonl").read_text().splitlines()]
    if len(rows) != 576 or json.loads((job / "complete.json").read_text())["n"] != len(
        rows
    ):
        raise ValueError("Expected full field panel")
    chosen = {
        r["portrait"]: r for r in rows if r["method"] == "balance" and r["i"] == 6
    }
    if set(chosen) != set(PEOPLE):
        raise ValueError("Missing test source")
    return chosen


def clip(target, job):
    token = target["full_sha"]
    x = verify(job / f"{token}.npy", token)
    if len(x) != 32:
        raise ValueError("Expected one complete stored block")
    return (
        torch.from_numpy(x[11 : 11 + FRAMES].copy())
        .permute(3, 0, 1, 2)[None]
        .float()
        .div_(127.5)
        .sub_(1.0)
        .bfloat16()
    )


def evaluate(video, truth, base):
    def crop(x):
        return x[:, 16:-16, 16:-16]

    y0, y, b = map(surface.y, (truth, video.clamp(-1, 1), base.clamp(-1, 1)))
    error = y - y0
    low = crop(error)
    fine = crop(surface.high(error))
    delta = crop(y - b)
    ref = crop(surface.high(y0))
    pred = crop(surface.high(y))
    mid = crop(surface.high(error, 7) - surface.high(error))
    movement = low.diff(dim=0)
    phase = low.reshape(len(low), 88, 4, 120, 4).mean((0, 1, 3))
    return {
        "psnr": float(-10 * torch.log10(low.square().mean() / 255**2)),
        "fine": float(fine.square().mean().sqrt()),
        "middle": float(mid.square().mean().sqrt()),
        "err": float(low.abs().mean()),
        "strength": float(pred.abs().mean() / ref.abs().mean().clamp_min(1e-5)),
        "movement": float(movement.abs().mean()) if len(movement) else 0.0,
        "phase_bias": float(phase.std()),
        "change": float(delta.abs().mean()),
        "limit": float(delta.abs().amax()),
    }


@torch.inference_mode()
def main(*, methods=surface.METHODS):
    if torch.cuda.is_available():
        raise ValueError("Use the offline CPU runner")
    from fixed import RELEASE, REPO, WEIGHTS, append, write

    if digest(WEIGHTS) != RELEASE:
        raise ValueError("Check VAE version")
    cpu = torch.device("cpu")
    factory = ModelLedger(
        dtype=torch.bfloat16, device=cpu, checkpoint_path=str(WEIGHTS)
    )
    encoder, decoder = factory.video_encoder(), factory.video_decoder()
    source = ROOT.parent / "field"
    items = targets(source)
    goals = 0
    for j, who in enumerate(PEOPLE):
        start = time.monotonic()
        path = REPO / "realtime/demo-avatars" / (who + ".png")
        still = load_image_conditioning(str(path), 384, 512, torch.bfloat16, cpu, crf=0)
        warm, features = trace(decoder, encoder(still))
        fit = surface.Readout.fit(still, warm, features)
        # The first row measures the best-case fit, never a validation.
        for kind, target in (
            ("fit", still),
            ("moves", motion(still)),
            ("clip", clip(items[who], source)),
        ):
            rgb, h = (
                (warm, features) if kind == "fit" else trace(decoder, encoder(target))
            )
            if target.shape != rgb.shape:
                raise ValueError("Unknown time support")
            for name in methods:
                restored = fit.apply(name, rgb, h)
                values = evaluate(restored, target, rgb)
                append("scores.jsonl", dict(key=who, method=name, panel=kind, **values))
                goals += 1
            print(who, kind, round(time.monotonic() - start, 2), goals, flush=True)
        append(
            "assets.jsonl",
            {"key": who, "png": digest(path), "source": items[who]["full_sha"]},
        )
    write(
        "complete.json",
        {"n": goals, "release": False, "weights": RELEASE, "frames": FRAMES},
    )


if __name__ == "__main__":
    main()
