"""Pair long high-noise anchor interventions across speaker and silence intervals.

The benchmark stores eight RGB samples per block locally. No sample is
sent to a third party. Timing includes both 16-frame calls, excludes I/O.
"""

import argparse
import json
import random
import time
from contextlib import nullcontext

import fixed as f
import numpy as np
import torch
from inputs import digest

from . import noise_anchor, thermal, warm_channel
from .appearance import GAINS as STYLES
from .appearance import Calibrate
from .engine import Renderer
from .graphs import add_options, configured
from .spectral import SinkResidual
from .value_anchor import WEIGHTS as ANCHORS
from .value_anchor import ValueAnchor
from .waveform import waveform

PORTRAITS = {
    "call02",
    "call07",
    "call08",
    "call10",
    "call09",
    "call03",
    "call04",
    "call06",
}
DETAIL = ("balance", "fp32", "shrink")
ROTATIONS = {"balance": 0, "near": 1, "away": -1}
GAINS = {
    "near": 0.0,
    "away": 0.0,
    "match": 0.0,
    "soft": 0.08,
    "firm": 0.24,
    "graph": 0.0,
    "cue": 0.0,
    "portrait": 0.0,
    "tracked": 0.0,
    "field": 0.0,
    "subpixel": 0.0,
    "cast5": 0.0,
    "guarded": 0.0,
    **dict.fromkeys(DETAIL, 0.0),
    **dict.fromkeys(noise_anchor.ARMS, 0.0),
    **dict.fromkeys(warm_channel.ARMS, 0.0),
    **dict.fromkeys(STYLES, 0.0),
    **dict.fromkeys(ANCHORS, 0.0),
}


def open_portrait(b, portrait, seed, *, warm=None, include_heldout=False):
    if portrait not in PORTRAITS and not (
        include_heldout and portrait in {"call01", "call05"}
    ):
        raise ValueError("Choose one of the fixed demo portraits")
    b.seed = seed
    b.open_session(f.REPO / "realtime" / "demo-avatars" / (portrait + ".png"))
    quiet = np.zeros((f.START + 7) * f.FS, dtype=np.int16)
    for _ in range(3):
        ready = f.gen(b, f.audio(b, quiet))
    assert b.position == f.START * f.FS
    if warm is not None:
        warm.append(ready.frames[-25:].copy())
    return f.take(b), ready.frames[-8:].copy()


def calibrate_exposure(
    person, initial, device, tracked=False, bias=False, *, joint=False
):
    from .portrait import Exposure

    folder = f.ROOT.parent / "regions"
    data = json.loads((folder / "regions.json").read_text())
    done = json.loads((folder / "complete.json").read_text())
    info = data[person]
    source = f.REPO / "realtime" / "demo-avatars" / (person + ".png")
    if (
        done["images"] != len(data)
        or info["sha"] != digest(source)
        or info["region"] is None
    ):
        raise ValueError("Missing or mismatched reference region")
    first = torch.as_tensor(initial[-1:], device=device)
    if joint:
        if bias or tracked:
            raise ValueError("Select a single exposure model")
        from .photometry import Joint

        return Joint(first, info["region"])
    if bias:
        from .photometry import Bias

        return Bias(first, info["region"], spatial=True)
    if tracked:
        from .photometry import Register

        return Register(first, info["region"], robust=False)
    return Exposure(first, info["region"])


def fit_portrait(b, person):
    """One extra single-frame decode, reusing the existing reference encoding."""
    from . import surface, surface_probe

    if b.reference is None or b.reference.shape[2] != 1:
        raise ValueError("Expected one encoded source image")
    path = f.REPO / "realtime/demo-avatars" / (person + ".png")
    source = surface_probe.load_image_conditioning(
        str(path), f.HEIGHT, f.WIDTH, b.dtype, b.device, crf=0
    )
    with torch.autocast("cuda", dtype=b.dtype):
        rgb, features = surface_probe.trace(b.modules.video_decoder, b.reference)
    return surface.Readout.fit(source, rgb, features)


def packet(renderer, signal, t, arm="match"):
    x = signal[t * f.FS : (t + 23) * f.FS].copy()
    # For the guard, treat only exact silence *including* the permitted
    # lookahead as listening. Release immediately before voiced input and
    # skip onset extrapolation. No pause labels enter the decision.
    profile = (
        None
        if arm == "cue"
        else ("quiet" if arm == "guarded" and not np.any(x) else "speaking")
    )
    return f.timed(renderer.render, x, 2, profile)


def invariant(b, engine, signal, h):
    # The zero intervention must be bit identical to the graph-only renderer.
    if engine.enhance is not None:
        engine.enhance.select(0.0)
    if engine.shift is not None:
        engine.shift.select(0)
    if engine.read_anchor is not None:
        engine.read_anchor.select("balance")
    pairs = []
    for strategy in [engine, None]:
        f.put(b, h)
        r = Renderer(b, engine=strategy, gain=1.0)
        pairs.append([f.hasharr(packet(r, signal, t)[0]) for t in [0, 16]])
    if pairs[0] != pairs[1]:
        raise ValueError("Zero-strength intervention changed baseline")
    return pairs[0]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--portraits", nargs="+", default=["call07", "call02"])
    p.add_argument(
        "--arms", nargs="+", choices=list(GAINS), default=["match", "soft", "firm"]
    )
    p.add_argument("--seed", type=int, default=5417)
    p.add_argument("--blocks", type=int, default=36)
    p.add_argument(
        "--use-cues",
        action="store_true",
        help="All arms use the existing quiet/onset policy",
    )
    p.add_argument(
        "--retain-pairs",
        action="store_true",
        help="Keep full-rate control and calibrated samples for private review",
    )
    p.add_argument(
        "--rest-ms",
        type=int,
        default=0,
        help="Cooldown between timed rounds, excluded from timings",
    )
    add_options(p)
    p.add_argument(
        "--share-reference",
        action="store_true",
        help="Apply the startup displacement through the frozen video input weights",
    )
    args = p.parse_args()
    detail = bool(set(DETAIL[1:]) & set(args.arms))
    if detail and (
        set(args.arms) != set(DETAIL)
        or not args.use_cues
        or args.freeze_text
        or f.WIDTH != 512
        or not args.retain_pairs
        or args.blocks != 24
        or set(args.portraits) != PORTRAITS
    ):
        p.error("Compare the precision and detail interventions on eight portraits")
    bias = bool({"field", "subpixel"} & set(args.arms))
    if bias and (
        set(args.arms) != {"balance", "field", "subpixel"}
        or not args.use_cues
        or args.freeze_text
        or f.WIDTH != 512
        or not args.retain_pairs
        or args.blocks != 24
    ):
        p.error("Test both color offsets against 24 blocks of calibrated output")
    feedback = bool(set(warm_channel.ARMS[1:]).intersection(args.arms))
    if args.share_reference and not feedback:
        p.error("Use all four reference conditions")
    if feedback and (
        tuple(args.arms) != warm_channel.ARMS
        or args.seed != 448712
        or args.blocks != 24
        or not args.use_cues
        or not args.cue_cache
        or f.WIDTH != 512
        or args.retain_pairs
        or set(args.portraits) != PORTRAITS
    ):
        p.error("Compare the reference channel on all eight matched sessions")
    initial_noise = bool(set(noise_anchor.ARMS[1:]).intersection(args.arms))
    if initial_noise and (
        tuple(args.arms) != noise_anchor.ARMS
        or args.seed != 448712
        or args.blocks != 24
        or not args.use_cues
        or not args.cue_cache
        or f.WIDTH != 512
        or args.retain_pairs
        or set(args.portraits) != PORTRAITS
    ):
        p.error("Compare both initial noise policies on all eight subjects")
    tint = "cast5" in args.arms
    tracked = "tracked" in args.arms
    if (tracked or tint) and (
        set(args.arms) != {"balance", "cast5" if tint else "tracked"}
        or not args.use_cues
        or args.freeze_text
        or f.WIDTH != 512
    ):
        p.error("Pair the registered exposure with the normal 512 calibration")
    rotated = bool(set(args.arms) & {"near", "away"})
    corrected = bool((set(ANCHORS) - {"balance"}) & set(args.arms))
    if corrected and (
        not args.shared
        or not args.cue_cache
        or not args.use_cues
        or f.WIDTH != 512
        or set(args.arms) != set(ANCHORS)
        or args.retain_pairs
        or args.reuse_history
    ):
        p.error("Value anchors need four arms with dynamic 512 cues")
    if rotated and (
        not args.shared
        or not args.use_cues
        or set(args.arms) != set(ROTATIONS)
        or args.retain_pairs
        or args.freeze_text
        or f.WIDTH != 512
    ):
        p.error("Anchor screen requires all three profiles, cues and shared 512 graphs")
    if (
        not rotated
        and not corrected
        and not tracked
        and not tint
        and not bias
        and not initial_noise
        and not feedback
        and not detail
        and args.use_cues
        and (
            args.freeze_text
            or set(args.arms) - ({"cue", "portrait"} | set(STYLES))
            or "cue" not in args.arms
        )
    ):
        p.error("Use cue and calibrated variants with dynamic text")
    if "portrait" in args.arms and (not args.use_cues or "balance" not in args.arms):
        p.error("Compare the portrait residual to both lighting controls")
    if args.retain_pairs and (
        not args.use_cues
        or "balance" not in args.arms
        or (
            args.blocks > 60
            and not (tint and args.blocks == 240 and args.portraits == ["call02"])
        )
    ):
        p.error("Retain a bounded cue/balance pair")
    if (
        not 0 <= args.rest_ms <= 2000
        or not 12 <= args.blocks <= 480
        or len(args.arms) != len(set(args.arms))
        or len(args.portraits) != len(set(args.portraits))
    ):
        raise ValueError("Invalid protocol")
    x = waveform(args.blocks)
    if args.retain_pairs:
        x.tofile(f.ROOT / "recorded.pcm")
    f.write("protocol.json", {**vars(args), "pcm": f.hasharr(x), "gains": GAINS})
    b = f.start()
    engine = configured(args)
    if corrected:
        engine.read_anchor = ValueAnchor(b.device)
    if rotated:
        from .rephase import AnchorShift

        probe = json.loads((f.ROOT.parent / "sinkprobe" / "bands.json").read_text())
        engine.shift = AnchorShift.from_probe(
            b.modules.transformer.velocity_model, b.device, probe
        )
        f.write(
            "anchors.json", {"selected": probe["selected"], "directions": ROTATIONS}
        )
    rng = random.Random(args.seed)
    count = 0
    before = None
    with f.sampler(b, 2):
        for j, person in enumerate(args.portraits):
            calibration = Calibrate(spatial="still" in args.arms)
            prior = noise_anchor.Prior() if initial_noise else None
            frames = [] if feedback else None
            with (
                b.modules.video_decoder.conv_norm_out.register_forward_hook(
                    calibration.observe
                ),
                prior.use() if prior else nullcontext(),
            ):
                h, initial = open_portrait(b, person, args.seed + j, warm=frames)
            if feedback:
                channels, audit = warm_channel.conditions(
                    b, frames.pop(), active=args.share_reference
                )
            np.save(f.ROOT / (person + ".npy"), initial, allow_pickle=False)
            local = None
            if "portrait" in args.arms or tracked or bias:
                local, elapsed = f.timed(
                    calibrate_exposure, person, initial, b.device, tracked, bias
                )
                f.append("regions.jsonl", {"key": person, "ms": elapsed})
            if detail:
                readout, elapsed = f.timed(fit_portrait, b, person)
                f.append("regions.jsonl", {"key": person, "ms": elapsed})
            if tint:
                from .photometry import TintGuard

                local, elapsed = f.timed(
                    TintGuard, torch.as_tensor(initial[-1:], device=b.device)
                )
                f.append("regions.jsonl", {"key": person, "ms": elapsed})
            if not j:
                if any(GAINS[arm] for arm in args.arms):
                    engine.enhance = SinkResidual(b)
                engine.prime(b)
            proof = invariant(b, engine, x, h)
            if before is None and args.rest_ms:
                before = thermal.sample()
            f.append(
                "guards.jsonl",
                {"portrait": person, "initial": f.hasharr(initial), "proof": proof},
            )
            states = {}
            for arm in args.arms:
                f.put(b, h)
                style = (
                    "balance"
                    if detail
                    or initial_noise
                    or feedback
                    or corrected
                    or rotated
                    or arm in {"portrait", "tracked", "cast5"}
                    else arm
                )
                states[arm] = Renderer(
                    b,
                    engine=engine,
                    channel=channels[arm] if feedback else None,
                    gain=0.0 if arm == "graph" else 1.0,
                    appearance=calibration.anchor.hook(style)
                    if style in STYLES
                    else None,
                    exposure=local
                    if arm in {"portrait", "tracked", "field", "cast5"}
                    else None,
                    rgb_hook=local.before_quantization if arm == "subpixel" else None,
                    readout=(readout, arm) if detail and arm != "balance" else None,
                )
            for i in range(args.blocks):
                if args.rest_ms:
                    time.sleep(args.rest_ms / 1000)
                if i % 10 == 0:
                    print(person, i, f.check_temp(), flush=True)
                    if before is not None:
                        thermal.verify(before, thermal.sample())
                order = args.arms.copy()
                rng.shuffle(order)
                noise = set()
                for arm in order:
                    r = states[arm]
                    if engine.shift is not None:
                        engine.shift.select(ROTATIONS[arm])
                    if engine.enhance is not None:
                        engine.enhance.select(GAINS[arm])
                    if corrected:
                        engine.read_anchor.select(arm)
                    policy = "cue" if args.use_cues else arm
                    with prior.use(arm) if prior else nullcontext():
                        front, a = packet(r, x, 32 * i, policy)
                        back, c = packet(r, x, 32 * i + 16, policy)
                    samples = np.concatenate([front[::4], back[::4]])
                    retained = None
                    if args.retain_pairs and arm in (
                        "cue",
                        "balance",
                        "portrait",
                        "tracked",
                        "field",
                        "subpixel",
                        "cast5",
                        *DETAIL[1:],
                    ):
                        retained = f.save(np.concatenate((front, back)))
                    np.save(
                        f.ROOT / f"{person}-{arm}-{i}.npy", samples, allow_pickle=False
                    )
                    assert r.cursor.position == (f.START + 32 * (i + 1)) * f.FS
                    assert f.exact(h[4], b.sink)
                    noise.add(f.hasharr(b.generator.get_state()))
                    f.append(
                        "blocks.jsonl",
                        {
                            "portrait": person,
                            "method": arm,
                            "i": i,
                            "sha": f.hasharr(samples),
                            "full_sha": retained,
                            "front": a,
                            "back": c,
                            "noise": f.hasharr(b.generator.get_state()),
                            "latent": f.hasharr(b.previous[0]),
                            "silence": args.blocks // 3 <= i < args.blocks // 2,
                        },
                    )
                    count += 1
                assert len(noise) == 1
            if feedback:
                for a in audit:
                    f.append(
                        "feedback.jsonl",
                        {"key": person, **a, **channels[a["method"]].stats()},
                    )
    if initial_noise:
        f.write(
            "prior.json", {"shared": noise_anchor.SHARED, "width": noise_anchor.TOKENS}
        )
    if corrected:
        f.write(
            "value.json",
            {"matches": engine.read_anchor.statistics(), "weights": ANCHORS},
        )
    change = thermal.verify(before, thermal.sample()) if before is not None else None
    f.write(
        "complete.json",
        {"n": count, "release": False, "thermal_us": change, **engine.stats()},
    )


if __name__ == "__main__":
    main()
