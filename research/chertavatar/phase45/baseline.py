"""Unchanged native, eager split and accelerated split on the same schedule."""

import argparse
import random
import time
from contextlib import contextmanager
from types import SimpleNamespace

import fixed as f
import numpy as np
import torch
from phase1_sweep import feed
from research.chertavatar.phase2.windows import WindowRenderer

from phase3 import thermal
from phase3.engine import Renderer
from phase3.graphs import streaming
from phase3.rollout import open_portrait

from .sequence import signal


def warm_decoder(b, g):
    """Validate untrimmed shapes before private graph pools consume memory.

    PixelFusion always compares the first use of each shape with the reference.
    Doing this after capture can allocate a full activation in FP32 and another
    BF16 copy at the precise point when memory pressure is highest.
    """
    import gc

    from phase3.engine import Engine

    h = f.take(b)
    e = Engine()
    e.pixels = g.pixels
    try:
        with torch.cuda.stream(torch.cuda.current_stream()):
            for trim in (False, True):
                f.put(b, h)
                r = Renderer(b, engine=e, trim=trim)
                pcm = np.full(23 * f.FS, 1024, dtype=np.int16)
                for _ in range(2):
                    r.render(pcm, 1, "speaking")
                f.put(b, h)
                r = Renderer(b, engine=e, trim=trim)
                r.render(np.zeros_like(pcm), 1, "quiet")
        torch.cuda.synchronize()
    finally:
        f.put(b, h)
    del r
    gc.collect()
    torch.cuda.empty_cache()


def engine(
    b,
    drop=(),
    width=16,
    *,
    serial=False,
    cue=None,
    sound=None,
    preflight=False,
    resident=False,
    host_cues=None,
    visibility=None,
    bare=False,
):
    opts = {
        "rotate": True,
        "fused_rms": True,
        "shared": True,
        "group_rows": True,
        "affine": True,
        "av_rows": True,
        "workspace": True,
        "reuse_history": "single",
        "cache_schedule": True,
        "prepared_audio": "graph",
        "cue_cache": True,
        "normalized_text": True,
        "pixels": True,
        "freeze_text": False,
        "swap_cues": True,
        "cache_reference": False,
    }
    for name in drop:
        if name not in opts:
            raise ValueError(name)
        opts[name] = None if isinstance(opts[name], str) else False
    g = streaming(SimpleNamespace(**opts))
    g.bare_control = bare
    g.interval_cue = cue
    g.serial_windows = serial
    g.window = width
    if sound is not None:
        if width != 32 or opts["av_rows"] or not serial:
            raise ValueError("Use --serial, whole blocks and --drop av_rows")
        sound.attach(g)
    if preflight:
        if width != 16 or g.pixels is None:
            raise ValueError("Preflight requires a fused split renderer")
        warm_decoder(b, g)
    if visibility is not None:
        if host_cues or resident or cue or width != 16:
            raise ValueError("Test visibility in isolation")
        with visibility.bind(g):
            g.prime(b, reclaim=True)
    elif host_cues:
        if resident:
            raise ValueError("Select exactly one bank")
        from .pipeline import prime as pipeline_prime

        pipeline_prime(g, b, host_cues)
    elif resident:
        from .resident import prime

        prime(g, b)
    else:
        g.prime(b, reclaim=True)
    return g


def digest(state):
    return [
        *state[:2],
        f.hasharr(state[2]),
        f.hasharr(state[3]),
        *[f.hasharr(z) for pair in state[4:6] for z in pair],
        str(state[6]),
    ]


@contextmanager
def solver(b, steps, bare=False):
    if not bare:
        with f.sampler(b, steps):
            yield
        return
    if steps != 2:
        raise ValueError("The bare control is a two-step ablation")
    original = b.sigmas
    try:
        b.sigmas = torch.tensor(f.STUDENT_SIGMAS, device=b.device, dtype=torch.float32)
        b._warm_history_shapes()
        b.reset()
        yield
    finally:
        b.sigmas = original
        b.reset()


def byte_count(prefix):
    return sum(z.numel() * z.element_size() for pair in prefix.values() for z in pair)


def measure(b, state, x, pos, mode, g, *, trim=False, look=7, style=None, due=None):
    f.put(b, state)
    torch.cuda.synchronize()
    front_stages = {}
    extra = {}
    if due is not None:
        from .metronome import PERIOD, wait_for

        if mode != "fast":
            raise ValueError("Pace individual packets only")
        t = wait_for(due)
    else:
        t = time.perf_counter()
    if mode == "native":
        y = f.gen(b, feed(x, pos)).frames
        t1 = time.perf_counter()
        kv = 0
    elif mode == "whole":
        r = Renderer(b, engine=g, trim=False)
        y = r.render(x[pos * f.FS : (pos + 39) * f.FS], 2, None)
        t1 = time.perf_counter()
        kv = 0
    else:
        if style is not None:
            r = style
            if r.cursor.position != state[0] or r.cursor.kv:
                raise ValueError("Wrong position")
        else:
            r = (
                WindowRenderer(b)
                if mode == "split"
                else Renderer(b, engine=g, trim=trim)
            )
        if look not in (0, 3, 7):
            raise ValueError(look)
        if mode == "fast" and getattr(g, "rgb_buffer", None) is not None:
            r.readback = g.rgb_buffer
        r.look = look
        one = r.render(x[pos * f.FS : (pos + 16 + look) * f.FS], 2, None)
        if due is not None:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        front_stages = b.last_stage_ms
        if mode == "fast" and getattr(g, "defer_prefix", False):
            kv = byte_count(g.branches[0].out)
        else:
            kv = r.retained_bytes()
        if due is not None:
            t2 = wait_for(due + PERIOD)
            extra["wakeup"] = [(t - due) * 1000, (t2 - (due + PERIOD)) * 1000]
        two = r.render(x[(pos + 16) * f.FS : (pos + 32 + look) * f.FS], 2, None)
        y = np.concatenate([one, two])
    torch.cuda.synchronize()
    end = time.perf_counter()
    if due is not None:
        end -= t2 - t1
    return (
        f.take(b),
        y,
        {
            "ms": 1000 * (end - t),
            "front": 1000 * (t1 - t),
            "back": 1000 * (end - t1),
            "prefix_bytes": kv,
            "stages": b.last_stage_ms,
            "front_stages": front_stages,
            **extra,
        },
    )


def pose(b, who, seed, calibrated=False):
    if not calibrated:
        h, initial = open_portrait(b, who, seed, include_heldout=True)
        return h, initial, None
    from phase3.appearance import Calibrate
    from phase3.rollout import calibrate_exposure

    cal = Calibrate()
    with b.modules.video_decoder.conv_norm_out.register_forward_hook(cal.observe):
        h, initial = open_portrait(b, who, seed, include_heldout=True)
    display = calibrate_exposure(who, initial, b.device, joint=True)
    style = {"gain": 1.0, "appearance": cal.anchor.hook("balance"), "exposure": display}
    return h, initial, style


def main(a):
    modes = a.modes.split(",")
    portraits = a.portraits.split(",")
    if len(set(modes)) != len(modes) or not set(modes) <= {
        "native",
        "whole",
        "split",
        "fast",
    }:
        raise ValueError("unknown arm")
    if a.blocks <= 0 or len(set(portraits)) != len(portraits):
        raise ValueError("Invalid sample definition")
    if set(modes) & {"native", "whole"} and a.look != 7:
        raise ValueError("Lookahead change requires split rendering")
    paced = getattr(a, "metronome", False)
    if paced and (a.cool or a.save or modes != ["fast"] or a.look != 7 or not a.mixed):
        raise ValueError(
            "Use the recorded half-packet replay without cooling or intermediate output"
        )
    if a.motion and (
        a.trim or modes != ["fast"] or a.steps != 4 or f.WIDTH != 512 or f.HEIGHT != 384
    ):
        raise ValueError("Time the untrimmed split motion decoder separately")
    if a.calibrated and (not a.trim or modes != ["fast"]):
        raise ValueError("Use calibrated trimmed graphs only")
    x = signal(a.blocks, a.mixed)
    f.write(
        "protocol.json",
        dict(**vars(a), pcm=f.hasharr(x), width=f.WIDTH, height=f.HEIGHT),
    )
    b = f.start()
    shuf = random.Random(206)
    exact = 0
    samples = 0
    with torch.inference_mode(), solver(b, a.steps, a.bare):
        warm, _ = open_portrait(b, "call02", a.seed)
        if "fast" in modes and "whole" in modes:
            raise ValueError("Each process owns one graph width")
        if a.stock_cache:
            if not set(modes) <= {"native", "split"}:
                raise ValueError("Run cached controls in an independent process")
            from realtime.gpu.prompt_cache import FixedPromptCache

            b.prompt_cache = FixedPromptCache(
                b.modules.transformer.velocity_model.transformer_blocks,
                a.steps,
                b.listening.profiles,
            )
            b._warm_history_shapes()
            b.prompt_cache.freeze()
            f.put(b, warm)
        sound = None
        if a.reuse:
            from .sound import SoundReuse

            if modes != ["whole"] or a.steps != 4:
                raise ValueError("Expected a four-step whole-block run")
            sound = SoundReuse(a.reuse, a.until, a.from_layer)
        g = (
            engine(
                b,
                a.drop,
                32 if "whole" in modes else 16,
                serial=a.serial,
                sound=sound,
                preflight=a.preflight,
                bare=a.bare,
                resident=a.resident,
                host_cues=getattr(a, "host_cues", None),
            )
            if {"fast", "whole"}.intersection(modes)
            else None
        )
        if getattr(a, "packed", False):
            from phase4 import border

            if modes != ["fast"] or not a.trim or not a.serial or a.steps != 4:
                raise ValueError("Use packed decoding with the ordered four-step split")
            g.pixels = border.Borders(
                b.modules.video_decoder, border.launch(), channel=True
            )
        if a.defer:
            from phase4.deferred import install

            if "fast" not in modes:
                raise ValueError("Only split graphs own a prefix")
            install(g)
            g.defer_prefix = True
        torch.cuda.empty_cache()
        print(
            "graph ready",
            g.stats()["text_bytes"] if g else None,
            torch.cuda.memory_allocated(),
            torch.cuda.memory_reserved(),
            flush=True,
        )
        qualified = None
        if getattr(a, "stage_rgb", False):
            from phase4.download import Readback

            if (
                (f.WIDTH, f.HEIGHT) != (640, 480)
                or not a.warm_extents
                or a.motion
                or a.calibrated
            ):
                raise ValueError("Use a single owner and warmed 640 layout")
            started = time.perf_counter()
            g.rgb_buffer = Readback(f.WIDTH, locked=True, partial=False)
            buffer_ms = 1000 * (time.perf_counter() - started)
        if getattr(a, "warm_extents", False):
            if not a.packed or not a.preflight or not a.host_cues:
                raise ValueError("Warm both captured packed extents only")
            # Cold-start cost, recorded separately. Use no evaluation audio.
            torch.cuda.synchronize()
            started = time.perf_counter()
            shaped = []
            for level in (1024, 0):
                synthetic = np.full(39 * f.FS, level, dtype=np.int16)
                measure(b, warm, synthetic, 0, "fast", g, trim=True)
                shaped.append(g.pixels.summary())
            torch.cuda.synchronize()
            elapsed = 1000 * (time.perf_counter() - started)
            qualified = shaped[-1]["verified"]
            f.write("layouts.json", dict(verified=shaped, ms=elapsed))
            if qualified != shaped[-1]["shapes"] or not qualified:
                raise ValueError("Border check failed")
            torch.cuda.empty_cache()
        for m in modes:
            measure(b, warm, x, 0, m, g, trim=a.trim, look=a.look)
            torch.cuda.empty_cache()
        before = thermal.sample()
        torch.cuda.reset_peak_memory_stats()
        for who in portraits:
            seed = a.seed + int(who[-2:]) - 1
            if a.open_rest:
                time.sleep(a.open_rest)
            h, initial, style = pose(b, who, seed, a.calibrated)
            if a.open_rest:
                time.sleep(a.open_rest)
            if style is not None:
                style = Renderer(b, engine=g, trim=True, **style)
            if a.motion:
                from .readout import Single

                style = Single(b, g, who, a.motion)
            f.append(
                "guards.jsonl",
                {"portrait": who, "seed": seed, "initial": f.hasharr(initial)},
            )
            if a.save:
                np.save(f.ROOT / (who + ".npy"), initial, allow_pickle=False)
            parents = dict.fromkeys(modes, h)
            if paced:
                from .metronome import PERIOD

                torch.cuda.synchronize()
                origin = time.perf_counter() + 0.050
            for i in range(a.blocks):
                order = modes.copy()
                shuf.shuffle(order)
                out = {}
                for m in order:
                    parents[m], y, stats = measure(
                        b,
                        parents[m],
                        x,
                        i * 32,
                        m,
                        g,
                        trim=a.trim,
                        look=a.look,
                        style=style,
                        due=origin + 2 * i * PERIOD if paced else None,
                    )
                    if b.position != (f.START + (i + 1) * 32) * f.FS or not f.exact(
                        b.sink, h[4]
                    ):
                        raise ValueError("Invalid media clock or identity sink")
                    out[m] = (f.hasharr(y), digest(parents[m]))
                    f.append(
                        "blocks.jsonl",
                        dict(
                            portrait=who,
                            i=i,
                            method=m,
                            sha=out[m][0],
                            state=out[m][1],
                            **stats,
                        ),
                    )
                    if a.save:
                        np.save(f.ROOT / f"{who}-{m}-{i}.npy", y, allow_pickle=False)
                    samples += 1
                    if a.cool:
                        time.sleep(a.cool)
                if {"whole", "native"}.issubset(out):
                    out["split"], out["fast"] = out["native"], out["whole"]
                if {"split", "fast"}.issubset(out):
                    eq = [
                        a == b
                        for a, b in zip(
                            [out["fast"][0], *out["fast"][1]],
                            [out["split"][0], *out["split"][1]],
                        )
                    ]
                    exact += int(all(eq))
                    print(who, i, "eq", eq, round(stats["ms"], 1))
                if i % 8 == 0:
                    thermal.verify(before, thermal.sample())
        thermal.verify(before, thermal.sample())
        if qualified is not None and g.pixels.summary()["shapes"] != qualified:
            raise ValueError("New pixel shape on a timed call")
        stats = g.stats() if g else {}
        if getattr(a, "stage_rgb", False):
            rgb = g.rgb_buffer
            count = 2 * (samples + 3)
            if (
                not rgb.free
                or sum(rgb.count) != count
                or rgb.transferred != count * rgb.resident
            ):
                raise ValueError("Incomplete pinned RGB replay")
            stats.update(
                pinned_bytes=stats["pinned_bytes"] + rgb.resident,
                rgb_bytes=rgb.resident,
                rgb_count=rgb.count,
                rgb_transferred=rgb.transferred,
                rgb_setup_ms=buffer_ms,
            )
        f.write(
            "complete.json",
            {
                "prefix": g.workspace.counts if a.defer else {},
                "samples": samples,
                "exact": exact,
                "peak": torch.cuda.max_memory_allocated(),
                "reserved": torch.cuda.max_memory_reserved(),
                "replay": g.replays if g else 0,
                "eager": g.eager if g else 0,
                "stats": stats,
                "thermal": thermal.sample(),
            },
        )


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=4, choices=(2, 4))
    p.add_argument("--mixed", action="store_true")
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--portraits", default="call02")
    p.add_argument("--seed", type=int, default=921401)
    p.add_argument("--drop", nargs="*", default=[])
    p.add_argument("--modes", default="native,split,fast")
    p.add_argument("--cool", type=float, default=0.0)
    p.add_argument("--open-rest", type=float, default=0.0)
    p.add_argument("--save", action="store_true")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--resident", action="store_true")
    p.add_argument(
        "--host-cues",
        choices=(
            "warm",
            "cold",
            "serial",
            "late1",
            "late2",
            "overlap1",
            "overlap2",
            "overlap3",
        ),
    )
    p.add_argument("--serial", action="store_true")
    p.add_argument("--stock-cache", action="store_true")
    p.add_argument("--defer", action="store_true")
    p.add_argument("--packed", action="store_true")
    p.add_argument("--warm-extents", action="store_true")
    p.add_argument("--stage-rgb", action="store_true")
    p.add_argument("--metronome", action="store_true")
    p.add_argument("--trim", action="store_true")
    p.add_argument("--calibrated", action="store_true")
    p.add_argument("--motion")
    p.add_argument("--bare", action="store_true")
    p.add_argument("--look", type=int, choices=(0, 3, 7), default=7)
    p.add_argument(
        "--reuse",
        choices=("capture", "first", "middle", "initial", "alternating", "late"),
    )
    p.add_argument("--until", type=int, default=48)
    p.add_argument("--from-layer", type=int, default=0)
    return p


if __name__ == "__main__":
    main(arguments().parse_args())
