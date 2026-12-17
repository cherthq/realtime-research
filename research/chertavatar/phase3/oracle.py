"""Measure decoder discontinuities against the identical uncut latent path.

The long reference is a diagnostic. It has future context that no causal
renderer can use. Never feed its output to a candidate or score it as time.
"""

import argparse
import random
import time
from contextlib import nullcontext
from functools import partial

import fixed as f
import history
import numpy as np
import torch
import torch.nn.functional as F

from . import overlap, padding, repair, thermal
from .boundary import curve, shift
from .decoder import decode_slice
from .engine import Renderer
from .rollout import open_portrait, packet, waveform

RUN = 6
ARMS = ("window", "match", "linear", "relax", "carry", "repeat", "damped")


class Record(Renderer):
    def decode_window(self, decoder, z, start, end, *args, **kwargs):
        self.windows.append((z.clone(), start, end))
        yield from super().decode_window(decoder, z, start, end, *args, **kwargs)


def concatenate(windows):
    """Verify exact committed prefixes before constructing the reference."""
    if len(windows) != 2 * RUN:
        raise ValueError("Unexpected capture length")
    full = [windows[0][0][:, :, :4]]
    for (a, s, t), (b, u, v) in zip(windows[::2], windows[1::2], strict=True):
        if (
            s != 0
            or t not in (16, 32)
            or (u, v) != (16, 32)
            or a.size(2) != 8
            or b.size(2) != 8
            or not torch.equal(a[:, :, :6], b[:, :, :6])
            or not torch.equal(full[-1], a[:, :, :4])
        ):
            raise ValueError("The continuous reference has different latent history")
        full.append(b[:, :, 4:])
    return torch.cat(full, dim=2)


def pad(z, mode):
    """A bounded, decoder-only placeholder beyond an actual end of window."""
    if mode not in ("repeat", "damped"):
        return z
    last = z[:, :, -1:]
    tail = last
    if mode == "damped":
        tail = last + 0.25 * (last - z[:, :, -2:-1])
    return torch.cat([z, tail], 2)


def replay(windows, decoder, generator, dtype, label, *, tail=None, end_hook=None):
    if end_hook is not None and label not in ("match", "window"):
        raise ValueError("A terminal probe must use the ordinary or corrected control")
    """The only state entering a decode is from committed earlier ticks."""
    if label in overlap.CONDITIONAL[2:]:
        return overlap.conditional(windows, decoder, generator, dtype, label)
    if label in overlap.OPTIONS:
        return overlap.replay(windows, decoder, generator, dtype, label)
    earlier = None
    features = None
    pending = []
    output = []
    width = 11 if label in ("relax", "linear") else 5
    fade = np.linspace(1.0, 0.0, width + 2)[:-1] if label == "linear" else curve(width)
    if label in ("decay", "soft"):
        fade = padding.decay(3 if label == "decay" else 1)
    weights = torch.as_tensor(fade, device=windows[0][0].device, dtype=dtype).view(
        1, 1, -1, 1, 1
    )

    def hook(module, args):
        (x,) = args
        if features is not None and label in (
            "match",
            "decay",
            "soft",
            "linear",
            "relax",
            "carry",
            "repeat",
            "damped",
        ):
            shift(features, x, weights)
        pending.append(x[:, :, 16:17].clone())

    # Match AvatarForeverBackend.generate, including autocast inside the VAE.
    with (
        torch.autocast("cuda", dtype=dtype),
        decoder.conv_norm_out.register_forward_pre_hook(hook),
    ):
        for z0, start, end in windows:
            z = z0
            if label == "carry" and earlier is not None:
                z = torch.cat([earlier, z], dim=2)
            if start == 16:
                earlier = z0[:, :, -6:-4]
            origin = (z.shape[2] - 8) * 8 + 25
            if end == 32 and start == 16:
                z = pad(z, label)
            plan = (
                padding.extend(decoder, label)
                if start == 16 and label in padding.RULES
                else nullcontext()
            )
            if start == 16 and end_hook is not None:
                plan = decoder.conv_out.register_forward_hook(end_hook)
            if start == 16 and label in repair.CASES:
                plan = decoder.conv_out.register_forward_hook(tail.hook(label))
            with plan:
                frames = decode_slice(
                    history.worker.decode_video,
                    z,
                    decoder,
                    origin + start,
                    origin + end,
                    generator=generator,
                )
            output.append(frames[:16])
            (features,) = pending
            pending.clear()
    return torch.cat(output)


def summarize(pred, target):
    """One sample per 25 Hz tick. Exclude the outermost blocks in reduction."""
    if (
        pred.dtype != torch.uint8
        or pred.shape != target.shape
        or pred.shape != (RUN * 32, 384, 512, 3)
    ):
        raise ValueError("Incompatible decoded pictures")

    def y(x):
        return x.float() @ x.new_tensor([0.299, 0.587, 0.114], dtype=torch.float32)

    a, b = y(pred), y(target)
    error = a - b
    high = error - F.avg_pool2d(
        error.unsqueeze(0), 3, 1, 1, count_include_pad=False
    ).squeeze(0)

    def changes(x):
        return torch.diff(x, dim=0, prepend=x[:1])

    def avg(x):
        return x.mean((1, 2))

    return {
        "luma": avg(error.abs()),
        "bias": avg(error),
        "mse": avg(error.square()),
        "temporal": avg(changes(error).abs()),
        "center": avg(changes(error)[:, 64:280, 128:384].abs()),
        "move": avg(changes(a).abs()),
        "true_motion": avg(changes(b).abs()),
        "edges": avg(high.abs()),
        "high_shift": avg(changes(high).abs()),
    }


def record(label, person, ms, pred, goal):
    data = summarize(pred, goal)
    values = torch.stack(list(data.values()), 1).tolist()
    for tick, row in enumerate(values):
        f.append(
            "reference.jsonl",
            {
                "method": label,
                "key": person,
                "tick": tick,
                **dict(zip(data, row, strict=True)),
            },
        )
    f.append(
        "cost.jsonl",
        {"method": label, "key": person, "ms": ms, "hash": f.hasharr(pred)},
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--confirm", action="store_true")
    intervention = p.add_mutually_exclusive_group()
    intervention.add_argument("--edges", action="store_true")
    intervention.add_argument("--overlap", action="store_true")
    intervention.add_argument("--conditional", action="store_true")
    intervention.add_argument("--calibration", action="store_true")
    intervention.add_argument("--startup", action="store_true")
    opts = p.parse_args()
    arms = (
        repair.ARMS
        if opts.calibration or opts.startup
        else padding.ARMS
        if opts.edges
        else overlap.CONDITIONAL
        if opts.conditional
        else overlap.ARMS
        if opts.overlap
        else ARMS
    )
    people = (
        ["call06", "call03", "call09", "call04"]
        if opts.confirm
        else ["call02", "call07", "call08", "call10"]
    )
    seed = 94721 if opts.confirm else 17421
    b = f.start()
    decoder = b.modules.video_decoder
    rng = random.Random(seed)
    x = waveform(RUN)
    f.write(
        "protocol.json",
        {
            "arms": arms,
            "portraits": people,
            "seed": seed,
            "blocks": RUN,
            "pcm": f.hasharr(x),
        },
    )
    before = thermal.sample()
    tail = None
    if opts.calibration:
        tail, ms = f.timed(
            repair.calibrate, decoder, b.dtype, next(decoder.parameters()).device
        )
        f.write(
            "calibration.json",
            {
                "ms": ms,
                "fields": repair.COUNT,
                "seed": repair.SEED,
                "sizes": {name: list(w.shape) for name, w in tail.weights.items()},
                "hashes": {name: f.hasharr(w) for name, w in tail.weights.items()},
            },
        )
    with f.sampler(b, 2):
        for j, person in enumerate(people):
            # Never include this unscored capture or its cooling in the cost.
            time.sleep(1.6)
            if opts.startup:
                capture = repair.StartupOverlap()
                with decoder.conv_out.register_forward_hook(capture.hook):
                    open_portrait(b, person, seed + j)
                tail, ms = f.timed(capture.fit)
                f.append(
                    "fit.jsonl",
                    {
                        "key": person,
                        "ms": ms,
                        "captures": capture.count,
                        "sizes": {k: list(v.shape) for k, v in tail.weights.items()},
                        "hashes": {k: f.hasharr(v) for k, v in tail.weights.items()},
                    },
                )
            else:
                open_portrait(b, person, seed + j)
            model = Record(b)
            model.windows = []
            print("capture", person, f.check_temp(), flush=True)
            raw = []
            for t in range(0, RUN * 32, 16):
                time.sleep(0.48)
                raw.append(packet(model, x, t, "cue")[0])
            raw = np.concatenate(raw)
            time.sleep(1.0)
            latent = concatenate(model.windows)
            with torch.autocast("cuda", dtype=b.dtype):
                values = list(
                    history.worker.decode_video(latent, decoder, generator=b.generator)
                )
            goal = torch.cat(values)[25:]
            if tuple(goal.shape) != raw.shape:
                raise ValueError("Reference interval mismatch")
            f.append(
                "paths.jsonl",
                {
                    "key": person,
                    "latent": f.hasharr(latent),
                    "reference": f.hasharr(goal),
                },
            )
            order = list(arms)
            rng.shuffle(order)
            source = partial(
                replay, model.windows, decoder, b.generator, b.dtype, tail=tail
            )
            time.sleep(0.8)
            warm = source("window")
            if not np.array_equal(warm.cpu().numpy(), raw):
                delta = np.abs(warm.cpu().numpy().astype(np.int16) - raw)
                raise ValueError(
                    f"Could not reproduce the original RGB, max={delta.max()}, "
                    f"mean={delta.mean()}, ticks={delta.reshape(-1, 16, 384 * 512 * 3).max((1, 2))}"
                )
            for label in order:
                time.sleep(0.76)
                pred, ms = f.timed(source, label)
                record(label, person, ms, pred, goal)
                print(person, label, round(ms), f.check_temp(), flush=True)
                thermal.verify(before, thermal.sample())
    f.write(
        "complete.json",
        {
            "rows": RUN * 32 * len(arms) * len(people),
            "thermal_us": thermal.verify(before, thermal.sample()),
        },
    )


if __name__ == "__main__":
    main()
