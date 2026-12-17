"""A controlled test of end-of-window correction with causal inference.

Build all labels from already generated video latents. Use the continuous
decoder only in the fit and scorer. Neither the candidate nor its checkpoint
can access the continuous decode, even in the timing run.
"""

import argparse
import json
import random
import time
from functools import partial

import fixed as f
import history
import numpy as np
import torch

from phase3 import oracle, thermal
from phase3.rollout import open_portrait, packet, waveform

from .edge import ARMS, RIDGE, TICKS, Fit

PREVIOUS = ("reference", "reference2")


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def read_plan():
    by_group = {}
    old = {}
    speech = waveform(oracle.RUN)
    for job in PREVIOUS:
        folder = f.ROOT.parent / job
        spec = json.loads((folder / "protocol.json").read_text())
        done = json.loads((folder / "complete.json").read_text())
        if (
            done["thermal_us"] != {"HW": 0, "SW": 0}
            or spec["pcm"] != f.hasharr(speech)
            or spec["blocks"] != 6
            or len(spec["portraits"]) != 4
        ):
            raise ValueError("Unmatched input protocol")
        by_group[job] = spec["portraits"]
        for index, name in enumerate(spec["portraits"]):
            (ref,) = [r for r in read(folder / "paths.jsonl") if r["key"] == name]
            rgb = {
                r["method"]: r["hash"]
                for r in read(folder / "cost.jsonl")
                if r["key"] == name
            }
            old[name] = (
                spec["seed"] + index,
                ref,
                {k: rgb[k] for k in ("window", "match")},
            )
    if len(old) != 8:
        raise ValueError("Expected distinct subjects")
    return by_group, old, speech


def capture(b, key, seed, pcm):
    open_portrait(b, key, seed)
    model = oracle.Record(b)
    model.windows = []
    raw = []
    for tick in range(0, 32 * oracle.RUN, 16):
        time.sleep(0.48)
        raw.append(packet(model, pcm, tick, "cue")[0])
    return model.windows, f.hasharr(np.concatenate(raw))


def learn(decoder, windows, target, generator, dtype, fit, name):
    back = 0

    def observe(module, args, out):
        nonlocal back
        if 0 < back < oracle.RUN - 1:
            end = 25 + 32 * (back + 1)
            fit.observe(name, args[0], out, target[:, :, end - TICKS : end])
        back += 1

    raw = oracle.replay(windows, decoder, generator, dtype, "window", end_hook=observe)
    if back != oracle.RUN:
        raise ValueError("Missing back half")
    return raw


def goal(decoder, windows, generator, dtype, *, fit=None, name=""):
    full = oracle.concatenate(windows)
    label = []

    def retain(module, args, output):
        if output.size(2) != 25 + 32 * oracle.RUN:
            raise ValueError("Unexpected teacher timeline")
        label.append(output.detach().clone())

    with (
        torch.autocast("cuda", dtype=dtype),
        decoder.conv_out.register_forward_hook(retain),
    ):
        video = torch.cat(
            list(history.worker.decode_video(full, decoder, generator=generator))
        )[25:]
    if len(label) != 1:
        raise ValueError("Unexpected teacher projection count")
    if fit is not None:
        ref = learn(decoder, windows, label.pop(), generator, dtype, fit, name)
    else:
        ref = None
    return video, ref


def measure(decoder, windows, generator, dtype, correction, name):
    kind, gain, fade = ARMS[name]
    active = correction.hook(name) if kind and gain else None
    return oracle.replay(
        windows,
        decoder,
        generator,
        dtype,
        "match" if fade else "window",
        end_hook=active,
    )


def archive(key, windows):
    # Private regeneration cache. No model weights, video, photos or audio
    # in the public result. Preserve the exact native dtype.
    first = windows[0][0]
    if first.dtype not in (torch.bfloat16, torch.float32, torch.float16):
        raise ValueError("Unexpected latent type")
    data = torch.cat([z.detach().cpu().view(torch.uint8) for z, _, _ in windows], 0)
    np.save(f.ROOT / f"{key}.npy", data.numpy(), allow_pickle=False)
    return {
        "dims": list(first.shape),
        "type": str(first.dtype),
        "sha": f.hasharr(data),
        "intervals": [[l, h] for _, l, h in windows],
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    groups, previous, speech = read_plan()
    if args.verify_only:
        return
    b = f.start()
    decoder = b.modules.video_decoder
    if decoder.causal or decoder.timestep_conditioning:
        raise ValueError("Need symmetric deterministic VAE")
    f.write(
        "protocol.json",
        {
            "methods": list(ARMS),
            "ridge": RIDGE,
            "groups": groups,
            "pcm": f.hasharr(speech),
            "seed": 42791,
            "blocks": oracle.RUN,
        },
    )
    before = thermal.sample()
    summaries = {}
    rng = random.Random(42791)
    # Complete all fits before evaluation. Persist only private capsules on
    # the device, each containing the small natural latent path.
    folds = {}
    with f.sampler(b, 2):
        for source, names in groups.items():
            fit = Fit()
            for key in names:
                seed, truth, control = previous[key]
                print("capture", key, flush=True)
                time.sleep(1.6)
                windows, digest = capture(b, key, seed, speech)
                if (
                    digest != control["window"]
                    or f.hasharr(oracle.concatenate(windows)) != truth["latent"]
                ):
                    raise ValueError("Changed streaming control")
                time.sleep(1)
                (video, base), ms = f.timed(
                    partial(goal, fit=fit, name=key),
                    decoder,
                    windows,
                    b.generator,
                    b.dtype,
                )
                if f.hasharr(video) != truth["reference"] or f.hasharr(base) != digest:
                    raise ValueError("Teacher or activation changed")
                info = archive(key, windows)
                f.append("paths.jsonl", {**truth, **info, "raw": digest, "ms": ms})
                summaries[key] = (windows, video.cpu())
                del base, video
                thermal.verify(before, thermal.sample())
            held = next(n for j, n in groups.items() if j != source)
            correction, ms = f.timed(
                partial(fit.finish, dtype=b.dtype),
                names,
                held,
                len(names) * (oracle.RUN - 2),
            )
            folds[source] = correction
            f.append(
                "weights.jsonl",
                {
                    "job": source,
                    "ms": ms,
                    "groups": fit.groups,
                    "hashes": {k: f.hasharr(w) for k, w in correction.weights.items()},
                    "bytes": sum(
                        v.element_size() * v.numel()
                        for v in correction.weights.values()
                    ),
                },
            )
            # Keep the small local matrices for a disjoint continuation check.
            for k, w in correction.weights.items():
                np.save(
                    f.ROOT / f"{source}-{k}.npy",
                    w.float().cpu().numpy(),
                    allow_pickle=False,
                )
            del fit
        for held in reversed(PREVIOUS):
            source = next(k for k in groups if k != held)
            correction = folds[source]
            for key in groups[held]:
                windows, target = summaries[key]
                target = target.to(b.device)
                run = partial(
                    measure, decoder, windows, b.generator, b.dtype, correction
                )
                time.sleep(1)
                # Warm every new operator before collecting clocks.
                if key == groups[held][0]:
                    for arm in ("aligned", "spatial", "constant", "dual"):
                        time.sleep(0.65)
                        run(arm)
                order = list(ARMS)
                rng.shuffle(order)
                for arm in order:
                    time.sleep(0.8)
                    pred, ms = f.timed(run, arm)
                    if (
                        arm in previous[key][2]
                        and f.hasharr(pred) != previous[key][2][arm]
                    ):
                        raise ValueError("Mismatched old decode")
                    oracle.record(arm, key, ms, pred, target)
                    print(source, key, arm, round(ms), f.check_temp(), flush=True)
                    thermal.verify(before, thermal.sample())
    f.write(
        "complete.json",
        {
            "rows": len(previous) * len(ARMS) * 32 * oracle.RUN,
            "thermal_us": thermal.verify(before, thermal.sample()),
            "controls": 16,
            "targets": 8,
        },
    )


if __name__ == "__main__":
    main()
