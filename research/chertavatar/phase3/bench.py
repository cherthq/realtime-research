"""Paired real H100 renders. Private RGB kept under CHERT_OUTPUT only."""

import argparse
import random
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import fixed as f
import numpy as np
import torch
from inputs import cases, digest
from phase1_sweep import feed, pcm, record, shifted
from research.chertavatar.phase2.bench import native
from research.chertavatar.phase2.windows import WindowRenderer

from . import thermal
from .appearance import GAINS as STYLES
from .appearance import Calibrate
from .detail import OutputHead, calibrate, constrain, cubic
from .engine import Engine, Renderer
from .intensity import ARMS, TemporalGain
from .interval_cues import ARMS as INTERVAL
from .interval_cues import IntervalCue, RegionCue, classify
from .lip_attention import ARMS as LIPS
from .lip_attention import LipAudio, load_location, location
from .locality import ARMS as AUDIO
from .locality import LocalAudio
from .phaseclock import HOLDS, TICKS, clock, quiet_clock, quiet_groups
from .quarter import GAINS as QUARTER
from .regions import REGIONAL
from .values import AREAS
from .values import build as arm_values

FS = f.FS
LEAD = {f"listen{n}": n for n in (0, 2, 4, 7)}
LEAD.update(dict.fromkeys(AREAS, 7))
DISPLAYS = {"cubic5", "mixed5", "tempo5", "strength5", "bounded5"}
LOCAL_CUES = {"joint0", "jointCue"}
LOCAL_LIGHT = {"joint", "jointRaw", "bounded5", *LOCAL_CUES, *REGIONAL}
TRACKING = {"tracked", "trimtrack", *LOCAL_LIGHT}
CORRECTIONS = {
    "exact": (0.0, 5),
    "weak": (0.5, 5),
    "match": (1.0, 5),
    "trimmed": (1.0, 5),
    "quick": (1.0, 2),
    "long": (1.0, 9),
    "band": (1.0, 9),
    **dict.fromkeys(STYLES, (1.0, 5)),
    **dict.fromkeys(LEAD, (1.0, 5)),
    **dict.fromkeys(DISPLAYS, (1.0, 5)),
    **dict.fromkeys(LIPS, (1.0, 5)),
    **dict.fromkeys(TRACKING, (1.0, 5)),
    **dict.fromkeys(TICKS, (1.0, 5)),
    **dict.fromkeys(HOLDS, (1.0, 5)),
    **dict.fromkeys(INTERVAL, (1.0, 5)),
    **dict.fromkeys(QUARTER, (1.0, 5)),
}


def make_head(label, image, device):
    weights = (
        cubic()
        if label == "cubic5"
        else calibrate(image, mixed=True, adaptive=label in ("strength5", "bounded5"))
    )
    if label == "bounded5":
        weights = constrain(weights, preserve_mean=True)
    return OutputHead(weights, device, temporal=label == "tempo5")


def backend(b, method, graphs=None, anchor=None, heads=None):
    if method in ("native", "adaptive"):
        return None
    if method == "checkpoint":
        return WindowRenderer(b, step=getattr(graphs, "window", 16))
    if (
        method in {"graph", "graphkv"}
        or method in CORRECTIONS
        or method in ARMS
        or method in AUDIO
    ):
        if graphs is None or graphs.model is not b.modules.transformer.velocity_model:
            raise ValueError("Unprimed graph renderer")
        gain, fade = CORRECTIONS.get(method, (0.0, 5))
        graphs.quiet_variant = method if method in AREAS else "quiet"
        if method in REGIONAL:
            graphs.interval_cue.regions = heads["mouth_regions"]
        if isinstance(graphs.enhance, LipAudio):
            graphs.enhance.attach(heads["lip"])
            graphs.enhance.select(method)
        elif isinstance(graphs.enhance, LocalAudio):
            graphs.enhance.select(method if method in AUDIO else "local0")
            if method in AUDIO:
                gain, fade = CORRECTIONS["match"]
        elif graphs.enhance is not None:
            graphs.enhance.select(method if method in ARMS else "neutral")
        style = (
            "balance"
            if method in DISPLAYS
            or method in QUARTER
            or method in TICKS
            or method in INTERVAL
            or method in HOLDS
            or method in TRACKING
            or method in LIPS
            else method
        )
        if method == "jointRaw":
            style = None
        return Renderer(
            b,
            engine=graphs,
            trim=method != "exact",
            narrow=method in ("trimmed", "trimtrack"),
            gain=gain,
            fade=fade,
            split="band" if method == "band" else None,
            appearance=anchor.hook(style) if style in STYLES else None,
            output_head=heads[method] if method in DISPLAYS else None,
            exposure=heads["joint" if method in LOCAL_LIGHT else "tracked"]
            if method in TRACKING
            else None,
            quiet_look=LEAD.get(method),
            quarter_fill=method if method in QUARTER else None,
        )
    if method in ("trim", "kv", "both"):
        return Renderer(b, engine=Engine(method != "trim"), trim=method != "kv")
    raise ValueError(method)


def render(b, runner, x, t, profile, method=None):
    if runner is None:
        return native(b, feed(x, t), "joint" if method == "adaptive" else "two")
    seen = x[t * FS : (t + runner.step + runner.look) * FS].copy()
    if method in INTERVAL:
        runner.engine.interval_cue.stage(method, seen.reshape(23, FS))
    if method in HOLDS:
        with quiet_clock(
            b.modules.transformer.velocity_model, method, t % 32, seen.reshape(23, FS)
        ):
            return runner.render(seen, 2, profile)
    return runner.render(seen, 2, profile)


def capture(b, d, runner, method, *args, pixels=None, **kwargs):
    # The two control arms must use the upstream decoder, even when a
    # single packed run also times the proposed graph and decoder paths.
    if pixels is not None and runner is not None and method != "checkpoint":
        with pixels.install(b.modules.video_decoder):
            return record_window(b, d, runner, method, *args, **kwargs)
    return record_window(b, d, runner, method, *args, **kwargs)


def record_window(
    b,
    d,
    runner,
    method,
    blocks,
    warm=False,
    *,
    keep_full=False,
    period_ms=0,
    cue_trial=False,
    natural_cues=False,
):
    x = pcm(d)
    if cue_trial:
        # A matched switching stress test, separate from the speech scores.
        x[32 * FS : 64 * FS] = 0
    if "digital_start" in d:
        # Model a new utterance. Retain the original recorded restart with
        # its preceding 40 ms and replace the earlier turn with silence.
        x[: d["digital_start"] * FS] = 0
    stride = 32 if runner is None else runner.step
    frames = []
    times = []
    torch.cuda.reset_peak_memory_stats()
    for t in range(0, blocks * 32, stride):
        if t % 32 == 0:
            start = time.monotonic()
        experiment = (
            clock(b.modules.transformer.velocity_model, TICKS[method])
            if method in TICKS
            else nullcontext()
        )
        with experiment:
            img, ms = f.timed(
                render,
                b,
                runner,
                x,
                t,
                None if cue_trial or natural_cues else "speaking",
                method,
            )
        if not warm:
            h, w = (480, 640) if method in DISPLAYS else (f.HEIGHT, f.WIDTH)
            assert img.shape == (stride, h, w, 3)
            if method in INTERVAL:
                idle, lead = classify(x[t * FS : (t + 23) * FS].reshape(23, FS))
                amount, pre = INTERVAL[method]
                f.append(
                    "intervals.jsonl",
                    {
                        "key": d["key"],
                        "shift": d["shift"],
                        "tick": t,
                        "method": method,
                        "profile": runner.active_profile,
                        "idle": idle,
                        "lead": lead,
                        "amount": amount,
                        "pre": pre,
                    },
                )
            if natural_cues and method in LIPS:
                f.append(
                    "prompts.jsonl",
                    {
                        "key": d["key"],
                        "shift": d["shift"],
                        "tick": t,
                        "method": method,
                        "profile": runner.active_profile,
                    },
                )
            if method in HOLDS or (natural_cues and method == "joint"):
                # Score the policy on exactly the 23 visible ticks. Keep
                # this audit outside the measured forward pass.
                groups = quiet_groups(x[t * FS : (t + 23) * FS].reshape(23, FS))
                f.append(
                    "positions.jsonl",
                    {
                        "key": d["key"],
                        "shift": d["shift"],
                        "tick": t,
                        "method": method,
                        "profile": runner.active_profile,
                        "gated": groups,
                        "delay": HOLDS.get(method, 0),
                    },
                )
            f.append(
                "packets.jsonl",
                {
                    "key": d["key"],
                    "method": method,
                    "shift": d["shift"],
                    "tick": t,
                    "ms": ms,
                    "stages": b.last_stage_ms,
                    "allocated": torch.cuda.memory_allocated(),
                    "peak": torch.cuda.max_memory_allocated(),
                },
            )
            frames.append(img)
        times.append(ms)
        # Pair the halves back-to-back. Only sleep after the entire 32-frame
        # compute interval, never inside a render or a reported latency.
        if period_ms and (t + stride) % 32 == 0:
            time.sleep(max(0.0, period_ms / 1000 - (time.monotonic() - start)))
    if warm:
        return times
    assert b.position == (f.START + 32 * blocks) * FS
    if getattr(runner, "channel", None) is not None:
        f.append(
            "portrait_cache.jsonl",
            {
                "key": d["key"],
                "shift": d["shift"],
                "method": method,
                "calls": len(times) * 2,
                **runner.channel.stats(),
            },
        )
    y = np.concatenate(frames)
    record(
        d,
        method,
        y,
        times,
        **({"first_sha": f.hasharr(y[:8])} if stride == 8 else {}),
        first_ticks=stride + (runner.look if runner is not None else 7),
        full_sha=f.save(y) if keep_full else f.hasharr(y),
        noise_sha=f.hasharr(b.generator.get_state()),
        latent_sha=[f.hasharr(z) for z in b.previous],
        peak=torch.cuda.max_memory_allocated(),
    )
    return times


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--methods", nargs="+", default=["native", "checkpoint", "trim", "kv", "both"]
    )
    p.add_argument("--cases", nargs="+", type=int, default=[0, 1])
    p.add_argument("--shifts", nargs="+", type=int, default=[0, 16])
    p.add_argument("--seed", type=int, default=1503)
    p.add_argument(
        "--native-steps",
        type=int,
        choices=(2, 4),
        default=2,
        help="Four steps are reserved for unsplit controls without the student adapter",
    )
    p.add_argument(
        "--pixels", action="store_true", help="Fuse PixelNorm and SiLU on graph arms"
    )
    p.add_argument(
        "--seed-offset",
        type=int,
        choices=(0, 30001, 50001, 86203),
        default=0,
        help="Use a new noise stream for replication",
    )
    p.add_argument(
        "--period-ms",
        type=int,
        choices=(0, 1280, 1600),
        default=0,
        help="Minimum interval between 32-tick pairs, outside timed work",
    )
    p.add_argument(
        "--rest-ms",
        type=int,
        default=0,
        help="Cool between complete clips, outside the measurement",
    )
    p.add_argument(
        "--restart-only",
        action="store_true",
        help="Use a silent lead-in to the marked restart",
    )
    p.add_argument(
        "--keep-full",
        action="store_true",
        help="Retain uncropped frames privately for the codec check",
    )
    from .graphs import add_options, configured

    add_options(p)
    p.add_argument(
        "--quarters",
        action="store_true",
        help="Retest the 8+7 window with one graph per available checkpoint",
    )
    p.add_argument(
        "--natural-cues",
        action="store_true",
        help="Keep the recorded PCM and select prompts from the observed ticks",
    )
    args = p.parse_args()
    if ("adaptive" in args.methods or args.native_steps == 4) and (
        set(args.methods) != {"native", "adaptive"}
        or args.pixels
        or args.restart_only
        or args.natural_cues
        or f.WIDTH != 512
    ):
        p.error("Compare adaptive cues with the unsplit fixed prompt only")
    if args.natural_cues and (
        not args.cue_cache
        or args.restart_only
        or (
            set(args.methods) != {"joint"}
            and set(args.methods) - (set(HOLDS) | set(LIPS) | set(INTERVAL))
        )
    ):
        p.error(
            "Use a speech cohort or the joint control with --cue-cache and no restart edits"
        )
    regional = bool(set(args.methods) & set(REGIONAL))
    combined = LOCAL_CUES <= set(args.methods) <= LOCAL_CUES | set(REGIONAL)
    if set(args.methods) & set(INTERVAL) and (
        f.WIDTH != 512
        or set(args.methods) - set(INTERVAL)
        or not args.natural_cues
        or args.swap_cues
        or not args.normalized_text
        or args.quarters
        or (
            not combined
            and (
                args.reuse_history
                or "cue0" not in args.methods
                or LOCAL_CUES.intersection(args.methods)
            )
        )
    ):
        p.error("Interval text needs a 512 moving-cue control with fixed quiet storage")
    if set(args.methods) & set(QUARTER) and (
        not args.quarters or "balance" not in args.methods
    ):
        p.error("Quarter support must be compared with an eight-tick balance control")
    if args.quarters and (
        not args.workspace
        or f.WIDTH != 512
        or set(args.methods)
        - {"checkpoint", "graph", "balance", "match", "exact", "trimmed", *QUARTER}
    ):
        p.error("8-tick testing requires the serialized 512 renderer")
    pixels = None
    if args.pixels:
        if set(args.methods) - ({"native", "checkpoint"} | set(CORRECTIONS)) or not (
            set(args.methods) & set(CORRECTIONS)
        ):
            p.error("Use at least one graph arm, with optional unmodified controls")
        from .pixels import PixelFusion

        pixels = PixelFusion()
    if not 0 <= args.rest_ms <= 1500:
        p.error("Choose 0 to 1500 ms")
    if args.restart_only and (set(args.methods) - set(LEAD) or args.freeze_text):
        p.error("A restart screen requires the dynamic listening graphs")
    if set(args.methods) & set(AREAS) and (
        not args.restart_only
        or not args.cue_cache
        or "listen7" not in args.methods
        or set(args.methods) - set(AREAS) - {"listen7"}
    ):
        p.error("Compare quiet value edits to listen7 with the dynamic projection bank")
    if f.WIDTH != 512 and (
        set(args.methods) & DISPLAYS
        or set(args.methods) - {"native", "graph", "checkpoint", *CORRECTIONS}
        or ("checkpoint" in args.methods and (f.WIDTH, f.HEIGHT) != (640, 480))
    ):
        p.error(
            "Use the 640 midpoint control or a supported decoder on the larger grid"
        )
    for items in (args.methods, args.cases, args.shifts):
        if len(set(items)) != len(items):
            p.error("Duplicate condition")
    if set(args.methods) & set(LIPS) and (
        f.WIDTH != 512 or "lip0" not in args.methods or set(args.methods) - set(LIPS)
    ):
        p.error("Mouth attention needs its own 512 control")
    if set(args.methods) & set(AUDIO) and set(args.methods) & set(ARMS):
        p.error("Separate the audio and video interventions")
    if set(args.methods) & set(TICKS) and set(args.methods) - set(TICKS):
        p.error("Compare cross-modal offsets against align0 separately")
    if set(args.methods) & set(HOLDS) and (
        set(args.methods) - set(HOLDS) or "hold0" not in args.methods
    ):
        p.error("Compare local offsets against hold0 separately")
    which = cases()
    if any(i < 0 or i >= len(which) for i in args.cases) or any(
        s < 0 or s >= 32 for s in args.shifts
    ):
        p.error("Invalid case or shift")
    root = Path(__file__).parent
    sources = {
        p.relative_to(root.parent).as_posix(): digest(p)
        for r in (root, root.parent / "phase2")
        for p in r.iterdir()
        if p.suffix in (".py", ".cu")
    }
    f.write(
        "protocol.json",
        {**vars(args), "width": f.WIDTH, "height": f.HEIGHT, "sources": sources},
    )
    b = f.start()
    count = 0
    rng = random.Random(args.seed)
    with f.sampler(b, args.native_steps):
        initial = {}
        graphs = None
        for shift in args.shifts:
            for i in args.cases:
                d = shifted(which[i], shift)
                d["seed"] += args.seed_offset
                if args.restart_only:
                    d["digital_start"] = d["offset"] + d["restart"] - 1
                if i not in initial:
                    c = Calibrate(spatial="still" in args.methods)
                    heads = {}
                    with b.modules.video_decoder.conv_norm_out.register_forward_hook(
                        c.observe
                    ):
                        if TRACKING.intersection(args.methods):
                            from .rollout import calibrate_exposure, open_portrait

                            h, ref = open_portrait(b, d["who"], d["seed"])
                            for kind, methods in (
                                ("tracked", {"trimtrack", "tracked"}),
                                ("joint", LOCAL_LIGHT),
                            ):
                                if methods.intersection(args.methods):
                                    heads[kind], cost = f.timed(
                                        partial(
                                            calibrate_exposure,
                                            tracked=kind == "tracked",
                                            joint=kind == "joint",
                                        ),
                                        d["who"],
                                        ref,
                                        b.device,
                                    )
                                    f.append(
                                        "regions.jsonl",
                                        {"key": d["key"], "head": kind, "ms": cost},
                                    )
                        else:
                            h = f.fresh(b, d["who"], d["seed"])
                    for label in sorted(set(args.methods) & DISPLAYS):
                        image = (
                            f.REPO / "realtime" / "demo-avatars" / (d["who"] + ".png")
                        )

                        heads[label], cost = f.timed(make_head, label, image, b.device)
                        f.append(
                            "heads.jsonl",
                            {"key": d["key"], "method": label, "ms": cost},
                        )
                    if regional:
                        heads["mouth_location"] = location(d["who"])
                    if set(args.methods) & set(LIPS):
                        heads["lip"], cost = f.timed(load_location, b, d["who"])
                        f.append("regions.jsonl", {"key": d["key"], "ms": cost})
                    initial[i] = h, b.reference, c.anchor, heads
                h, b.reference, anchor, heads = initial[i]
                b.seed = d["seed"]
                end = (
                    224
                    if shift == 0 and not d["warnings"]
                    else ((d["offset"] + d["restart"] + 26) // 32 + 1) * 32
                )
                if not count:
                    if set(args.methods) & (
                        {"graph", "graphkv"} | set(CORRECTIONS) | set(ARMS) | set(AUDIO)
                    ):
                        if {"graph", "graphkv"} <= set(args.methods):
                            raise ValueError("One graph set per process")
                        graphs = configured(args, projected="graphkv" in args.methods)
                        graphs.window = 8 if args.quarters else 16
                        norm = graphs.norm
                        if set(args.methods) & set(INTERVAL):
                            if regional:
                                LipAudio(b).check_layout(b)
                                graphs.interval_cue = RegionCue(b.device)
                                heads["mouth_regions"] = (
                                    graphs.interval_cue.materialize(
                                        heads["mouth_location"]
                                    )
                                )
                            else:
                                graphs.interval_cue = IntervalCue(b.device)
                        if set(args.methods) & set(ARMS):
                            graphs.enhance = TemporalGain(b)
                        if set(args.methods) & set(AUDIO):
                            graphs.enhance = LocalAudio(b)
                        if set(args.methods) & set(LIPS):
                            graphs.enhance = LipAudio(b)
                            graphs.enhance.check_layout(b)
                            graphs.enhance.attach(heads["lip"])
                            graphs.enhance.select("lip0")
                        _, prime_ms = f.timed(graphs.prime, b)
                        if set(args.methods) & set(AREAS):
                            audit, ms = f.timed(arm_values, graphs.slots)
                            f.write("edits.json", {**audit, "ms": ms})
                        print("prime", prime_ms)
                        f.write(
                            "prime.json",
                            {
                                "ms": prime_ms,
                                "text_bytes": graphs.stats()["text_bytes"],
                            },
                        )
                        if norm:
                            f.write(
                                "normalization.json",
                                {str(k): v for k, v in norm.counts.items()},
                            )
                    for method in args.methods:
                        f.put(b, h)
                        warm = capture(
                            b,
                            d,
                            backend(b, method, graphs, anchor, heads),
                            method,
                            1,
                            True,
                            pixels=pixels,
                        )
                        f.append("warm.jsonl", {"method": method, "ms": warm})
                        print("warm", method, warm)
                if not count:
                    before = thermal.sample()
                if regional and "mouth_regions" not in heads:
                    heads["mouth_regions"] = graphs.interval_cue.materialize(
                        heads["mouth_location"]
                    )
                methods = list(args.methods)
                rng.shuffle(methods)
                for method in methods:
                    if args.rest_ms:
                        time.sleep(args.rest_ms / 1000)
                    f.put(b, h)
                    times = capture(
                        b,
                        d,
                        backend(b, method, graphs, anchor, heads),
                        method,
                        end // 32,
                        pixels=pixels,
                        keep_full=args.keep_full,
                        period_ms=args.period_ms,
                        natural_cues=args.natural_cues,
                    )
                    if method in ARMS:
                        f.append(
                            "intensity.jsonl",
                            {
                                "method": method,
                                "key": d["key"],
                                "shift": shift,
                                "cfi": graphs.enhance.readings.tolist(),
                            },
                        )
                    count += 1
                    if count % 8 == 0:
                        thermal.verify(before, thermal.sample())
                    print(
                        count,
                        d["key"],
                        shift,
                        method,
                        round(sum(times) * 32 / end),
                        f.check_temp() if count % 2 == 0 else "",
                    )
    if pixels:
        f.write("pixels.json", pixels.summary())
    f.write(
        "complete.json",
        {
            "clips": count,
            "release": False,
            "thermal_us": thermal.verify(before, thermal.sample()),
            **(graphs.stats() if graphs else {}),
        },
    )


if __name__ == "__main__":
    main()
