"""Score raw decoder planes, using an identical face transform per display pair."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .alignment import Register
from .palette import PORTRAITS

JOBS = {
    "face": (PORTRAITS, 24),
    "longface": (("call02",), 240),
    "marathon": (("call07",), 240),
}


def summarize(register, low, region):
    """Foreground proxy from warm-up coordinates. Not a segmentation."""
    import torch

    shifted, dx, dy = register.translation(low)
    fixed = register.guard.chroma(low)
    aligned = register.guard.chroma(shifted)
    x, y, d = region
    inside = ((register.x * 8 + 4 - x) / (0.75 * d)) ** 2 + (
        (register.y * 8 + 4 - y - 0.26 * d) / d
    ) ** 2 < 1
    if not inside.any() or inside.all():
        raise ValueError("Bad reference support")
    power = fixed.square().mean(1)
    kept = aligned.square().mean(1)

    # Measure the signed update after averaging and compressing it to
    # the denoiser grid, exactly as for the feedback pilot.
    def reduce(signal):
        return torch.nn.functional.avg_pool2d(signal.mean(0, keepdim=True), 4)

    fields = {
        "dx": dx.float(),
        "dy": dy.float(),
        "moves": ((dx != 0) | (dy != 0)).float(),
        "inside": power[:, inside].mean(1),
        "outside": power[:, ~inside].mean(1),
        "inside_new": kept[:, inside].mean(1),
        "outside_new": kept[:, ~inside].mean(1),
    }
    a = reduce(fixed)
    b = reduce(aligned)
    return (
        fields,
        fixed,
        aligned,
        {
            "fraction": float(inside.float().mean()),
            "peak": float(0.21 * a.abs().max()),
            "after": float(0.21 * b.abs().max()),
            "change": float((a - b).square().mean().sqrt()),
        },
    )


def captures(root, regions):
    import torch

    from phase3.axis_design import CONFIRM
    from phase3.photometry import TintGuard

    from .propagation_design import TRIALS

    src = root / "propagate"
    info = json.loads((src / "complete.json").read_text())
    hashes = read(src / "inputs.jsonl", ("job", "i"))
    if len(hashes) != info["inputs"] or len(hashes) != len(TRIALS) * 240:
        raise ValueError("Incomplete history")
    for job in TRIALS:
        key = CONFIRM[job][0]
        prior = read(root / job / "blocks.jsonl", ("method", "i"))
        initial = np.load(root / job / (key + ".npy"), allow_pickle=False)
        reg = Register(TintGuard(torch.from_numpy(initial)))
        for i in range(240):
            rgb = np.load(src / f"{job}-{i}.npy", allow_pickle=False)
            ref = hashes[job, i]
            if (
                rgb.shape != (16, 48, 64, 3)
                or rgb.dtype != np.uint16
                or rgb.max() > 255 * 64
                or ref["sha"] != hashlib.sha256(rgb.tobytes()).hexdigest()
                or ref["source"] != prior["balance", i]["latent"]
            ):
                raise ValueError("Unexpected input plane")
            x = torch.from_numpy(rgb.astype(np.float32)).permute(0, 3, 1, 2) / 64
            p, _, _, total = summarize(reg, x, regions[key]["region"])
            yield {
                "job": job,
                "key": key,
                "i": i,
                **total,
                **{k: float(v.mean()) for k, v in p.items()},
            }


def read(path: Path, fields):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    index = {tuple(r[k] for k in fields): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Repeated input")
    return index


def sharpness(rgb, trans):
    import cv2

    from phase3.score_color import LUMA

    crop = cv2.warpAffine(rgb, trans, (112, 98), flags=cv2.INTER_LINEAR)
    patch = crop[8:80, 12:100].astype(np.float32) @ LUMA
    return float(cv2.Laplacian(patch, cv2.CV_32F).var())


def diagnostic(pic, trans, base, matches):
    """Measure the same five highest-error cells before and after treatment."""
    import cv2

    from phase3.score_color import LUMA, planes

    diff = planes(trans, pic) - base
    lum = diff @ LUMA
    energy = np.linalg.norm(diff - lum[..., None], axis=-1)
    if matches is None:
        matches = np.zeros(energy.shape, bool)
        matches.flat[np.argsort(energy, axis=None)[-5:]] = True
    rgb = (
        cv2.warpAffine(pic, trans, (112, 98), flags=cv2.INTER_LINEAR)[8:80, 12:100]
        .reshape(9, 8, 11, 8, 3)
        .astype(np.float32)
    )
    mis = np.abs(lum)
    texture = (rgb @ LUMA).std((1, 3))
    clipped = ((rgb <= 1) | (rgb >= 254)).any(-1).mean((1, 3))
    cols, lines = np.meshgrid(np.arange(11), np.arange(9))
    area = (cols <= 1) | (cols >= 9) | (lines == 0) | (lines == 8)
    extra = {}
    for name, field in (
        ("error", energy),
        ("mismatch", mis),
        ("saturation", clipped),
        ("spread", texture),
        ("edges", area),
    ):
        for group, ok in (("top", matches), ("middle", ~matches)):
            extra[group + "_" + name] = float(field[ok].mean())
    return matches, extra


def pictures(root, regions, mesh, *, face_only, grid=False, ablate=False):
    import torch
    from torch.nn import functional as F

    from phase3.photometry import Joint, luma
    from phase3.score_color import LUMA, load, mapping, measure, planes

    from .face_color import FaceColor
    from .face_policy import ABLATIONS, GRID, LAYER_MODES

    for job, (portraits, blocks) in JOBS.items():
        src = root / job
        data = read(src / "blocks.jsonl", ("portrait", "method", "i"))
        guards = read(src / "guards.jsonl", ("portrait",))
        for key in portraits:
            reg = regions[key]["region"]
            warm = load(src, key, guards[(key,)]["initial"])[-1]
            base = planes(mapping(mesh, warm), warm)
            controller = Joint(torch.from_numpy(warm[None].copy()), reg)
            if face_only:
                face_layer = FaceColor(
                    torch.from_numpy(warm[None].copy()),
                    reg,
                    mode="turn3" if ablate else "track",
                )
            else:
                align = Register(controller.tint)
            previous = {}
            for i in range(blocks):
                cue, balance = (data[key, n, i] for n in ("cue", "balance"))
                if (
                    cue["noise"] != balance["noise"]
                    or cue["latent"] != balance["latent"]
                ):
                    raise ValueError("The controls do not share motion")
                raw = load(src, f"{key}-cue-{i}", cue["sha"])[::4]
                x = torch.from_numpy(
                    load(src, f"{key}-balance-{i}", balance["sha"])[::4].copy()
                )
                high = F.avg_pool2d(x.permute(0, 3, 1, 2).float(), 4, 4)
                low = F.avg_pool2d(high, 2, 2)
                if face_only:
                    fixed = controller.tint.chroma(low)
                    fit, linear = controller.transform(luma(low), luma(high))
                    light = controller.light_at(luma(low), *fit)[:, None]
                    q = dict(zip(("dx", "dy", "quality", "level"), fit, strict=True))
                else:
                    q, fixed, move, _ = summarize(align, low, reg)
                    light = controller.light(luma(low), luma(high))[:, None]
                original = controller(x)

                # Apply both through the same quantizer. Use the control
                # verbatim if the displacement is zero.
                def apply(maps, x=x):
                    y = F.interpolate(
                        maps, size=(384, 512), mode="bilinear", align_corners=False
                    )
                    return (x + y.permute(0, 2, 3, 1)).round_().clamp_(0, 255).byte()

                if not torch.equal(original, apply(light + fixed)):
                    raise ValueError("Original display is not repeatable")
                outputs = {"fixed": original}
                if face_only:
                    for mode in (
                        ABLATIONS if ablate else (GRID if grid else LAYER_MODES)
                    ):
                        outputs[mode] = apply(
                            light
                            + fixed
                            + face_layer.local(low, fixed, fit, mode, linear)
                        )
                    if i == 0 and not torch.equal(
                        outputs[face_layer.mode], face_layer(x)
                    ):
                        raise ValueError(
                            "Timing path and offline scoring path disagree"
                        )
                else:
                    changed = torch.where(
                        q["moves"][:, None, None, None].bool(),
                        apply(light + move),
                        original,
                    )
                    outputs["shift"] = changed
                for t, pic in enumerate(raw):
                    trans = mapping(mesh, pic)
                    matches = None
                    for method, y in outputs.items():
                        extra = {}
                        if ablate:
                            matches, extra = diagnostic(
                                y[t].numpy(), trans, base, matches
                            )
                        face = planes(trans, y[t].numpy())
                        delta = face - previous.get(method, face)
                        previous[method] = face
                        uv = delta - (delta @ LUMA)[..., None]
                        yield {
                            "job": job,
                            "key": key,
                            "method": method,
                            "i": 2 * i + t,
                            "changed": not torch.equal(
                                original[t], y[t] if face_only else changed[t]
                            ),
                            **(
                                {"detail": sharpness(y[t].numpy(), trans)}
                                if face_only
                                else {}
                            ),
                            **{k: float(v[t]) for k, v in q.items()},
                            **measure(base, face),
                            **extra,
                            "step": float(np.median(np.linalg.norm(uv, axis=-1))),
                        }
            print(job, key, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--captured", action="store_true")
    group.add_argument("--face", action="store_true")
    group.add_argument("--grid", action="store_true")
    group.add_argument("--ablate", action="store_true")
    args = cli.parse_args()
    # Use the scorer's import order for the mixed MediaPipe/Torch environment.
    from contextlib import nullcontext

    from phase3.score_color import ROOT, mp

    regions = json.loads((ROOT.parent / "regions/regions.json").read_text())
    import torch

    reader = (
        nullcontext()
        if args.captured
        else mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        )
    )
    n = 0
    with torch.inference_mode(), reader as mesh, (ROOT / "trace.jsonl").open("x") as f:
        stream = (
            captures(ROOT.parent, regions)
            if args.captured
            else pictures(
                ROOT.parent,
                regions,
                mesh,
                face_only=args.face or args.grid or args.ablate,
                ablate=args.ablate,
                grid=args.grid,
            )
        )
        for row in stream:
            print(json.dumps(row, allow_nan=False), file=f)
            n += 1
    (ROOT / "complete.json").write_text(json.dumps({"rows": n}))


if __name__ == "__main__":
    main()
