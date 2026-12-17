"""Offline paired 8-tick repair. Never mutate a picture or an utterance in flight."""

import argparse
import time
from pathlib import Path

import fixed as f
import numpy as np
import torch
from inputs import cases, digest
from phase1_sweep import pcm, shifted
from research.chertavatar.phase2.codec_probe import decoded
from research.chertavatar.phase2.proof import compare, footprint
from video_codec import encode

from phase3 import thermal
from phase3.appearance import Calibrate
from phase3.engine import Renderer
from phase3.graphs import streaming, streaming_options
from phase3.rollout import calibrate_exposure, open_portrait

from .cut import Intercept, suffix_engine
from .separate import pictures

FS = f.FS
QUIET = np.zeros(23 * FS, np.int16)


def positions(d):
    """Two disjoint 16-tick spans, selected entirely from input audio."""
    source = pcm(d)[d["offset"] * FS : -96 * FS]
    ticks = len(source) // FS
    energy = np.mean(
        source[: ticks * FS].astype(np.float64).reshape(ticks, FS) ** 2, axis=1
    )
    choices = []
    for lo, hi in ((0, ticks // 2), (ticks // 2, ticks)):

        def score(i):
            return min(float(energy[j : j + 8].mean()) for j in (i, i + 8))

        at = max(range(lo, hi - 15), key=score)
        if score(at) <= 0:
            raise ValueError("Need speech on both halves of the source packet")
        choices.append(d["offset"] + at)
    return choices


def prepared(b, d):
    calibration = Calibrate()
    with b.modules.video_decoder.conv_norm_out.register_forward_hook(
        calibration.observe
    ):
        h, reference = open_portrait(b, d["who"], d["seed"], include_heldout=True)
    exposure = calibrate_exposure(
        d["who"], reference, b.device, tracked=False, joint=True
    )
    return h, {
        "gain": 1.0,
        "fade": 5,
        "appearance": calibration.anchor.hook("balance"),
        "exposure": exposure,
    }


def material(b, h, opts, engine, wave, place, i, owner=Intercept, *, sustained=False):
    """Both phases include the same preceding 16 speech ticks."""
    f.put(b, h)
    r = (owner if engine.save_eight else Renderer)(b, engine=engine, **opts)
    lead = 48 if sustained and i == 16 else 32 if sustained else 32 - i
    if place < lead:
        raise ValueError("Insufficient warmup")
    for k in range(0, lead, 16):
        j = place - lead + k
        r.render(wave[j * FS : (j + 23) * FS].copy(), 2 if sustained else 1, None)
    if len(r.cursor.pcm) != i * FS:
        raise ValueError("Bad position in the model block")
    return r, wave[place * FS : (place + 23) * FS].copy()


def send(r, chunk):
    if isinstance(r, Intercept):
        return r.hold(chunk)
    return r.render(chunk, 2, None), None


def after(r):
    return r.render(QUIET, 3, None)


def coded(images, back, original_head=None):
    joined = encode(images, True)
    if original_head is None:
        arm = joined
    else:
        arm = original_head + encode(images[8:], True)
    actual = arm + encode(back, True)
    movie = np.stack(list(decoded(actual)))
    if movie.shape != (32, 384, 512, 3):
        raise ValueError("Missing decoded pictures")
    return f.save(movie), len(arm), len(joined), f.hasharr(movie[:8])


def cut(r, chunk, quarter, case, *, smoke=False):
    parent = r.cursor
    torch.cuda.reset_peak_memory_stats()
    (source, tail), service = f.timed(send, r, chunk)
    original = r.cursor
    old = after(r)
    held = r.cursor.state
    out = dict(
        **case,
        service=service,
        source=f.hasharr(source),
        old=f.hasharr(old),
        noise=f.hasharr(held[2]),
        peak=torch.cuda.max_memory_allocated(),
    )
    if tail is None:
        return out
    retained = footprint(
        (
            tail,
            getattr(parent.cache, "video_bank", None),
            getattr(original.cache, "video_bank", None),
        )
    )
    extra = footprint((tail.last, tail.features))
    # Run the alternative after the old branch has occupied graph scratch.
    (fixed, revised), repair = f.timed(r.repair, tail, quarter)
    compare(held, r.cursor.state)
    wire, codec = f.timed(encode, fixed, True)
    r.restore(revised)
    resumed, resume = f.timed(after, r)
    final = r.cursor
    assert torch.equal(held[2], final.state[2])
    assert final.position == parent.position + 32 * FS
    active = chunk.copy()
    active[8 * FS :] = 0
    # This control knows about the cancellation in advance. It is *not*
    # eligible for publication since even its first 8 frames can change.
    r.restore(parent)
    guide = r.render(active, 2, None)
    follow = after(r)
    expected = r.cursor.state
    assert torch.equal(held[2], expected[2])
    if (
        not np.array_equal(final.state[3], expected[3])
        or np.any(final.pcm)
        or np.any(revised.pcm[8 * FS :])
    ):
        raise ValueError("Future speech persisted in the waveform")
    # Overwrite the quarter workspace as well, then repeat the intervention.
    r.restore(parent)
    other = chunk.copy()
    other[: 8 * FS] = 0
    other[8 * FS : 16 * FS] = chunk[: 8 * FS]
    if np.array_equal(other, chunk):
        raise ValueError("Missing counterfactual")
    _, challenger = r.hold(other)
    r.repair(challenger, quarter)
    del challenger
    if smoke:
        import threading

        from research.chertavatar.phase2 import RenderAborted

        stop = threading.Event()
        stop.set()
        owner = r.cursor
        try:
            r.repair(tail, quarter, stop)
        except RenderAborted:
            if owner is not r.cursor:
                raise ValueError("Failed rollback after cancelled refresh")
        else:
            raise ValueError("Stale output")
    again, second = r.repair(tail, quarter)
    if not np.array_equal(again, fixed):
        raise ValueError("Different refresh")
    r.restore(second)
    if not np.array_equal(after(r), resumed):
        raise ValueError("Continuation changed after replay")
    compare(final.state, r.cursor.state)
    # Safety of continuing the original path must survive both replacements.
    r.restore(original)
    assert np.array_equal(old, after(r))
    compare(held, r.cursor.state)

    actual = np.concatenate((source[:8], fixed))
    peak = torch.cuda.max_memory_allocated()
    start = encode(source, True)
    _, rest = pictures(start, 8)
    original_head = start[: len(start) - len(rest)]
    methods = []
    for name, images, later in (
        ("original", source, old),
        ("repair", actual, resumed),
        ("oracle", guide, follow),
    ):
        stored, split, whole, prefix = coded(
            images, later, original_head if name == "repair" else None
        )
        methods.append(
            {
                "method": name,
                "raw": f.save(np.concatenate((images, later))),
                "wire": stored,
                "split": split,
                "whole": whole,
                "head": f.hasharr(images[:8]),
                "prefix": prefix,
            }
        )
    assert (
        methods[0]["head"] == methods[1]["head"]
        and methods[0]["prefix"] == methods[1]["prefix"]
    )
    return dict(
        **out,
        repair=repair,
        codec=codec,
        resume=resume,
        bytes=len(wire),
        stored=retained,
        extra=extra,
        total_peak=peak,
        methods=methods,
        restored=True,
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    streaming_options(p)
    p.add_argument("--plain", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--motion", action="store_true")
    p.add_argument("--spatial", action="store_true")
    p.add_argument("--trajectory", choices=("onset", "sustained"))
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--confirm-motion", action="store_true")
    p.add_argument("--code-anchor", action="store_true")
    p.add_argument("--solve-joins", action="store_true")
    args = p.parse_args()
    owner, experiment = Intercept, cut
    if args.solve_joins and not args.code_anchor:
        p.error("Join controls require matched speculative trajectories")
    if args.code_anchor and (args.confirm_motion or not args.trajectory):
        p.error("Anchoring compares a full trajectory without the registration step")
    if args.confirm_motion:
        if not args.trajectory:
            p.error("A confirmation needs a trajectory panel")
        from concurrent.futures import ThreadPoolExecutor

        import cv2

        from .rigid import configure_reference

        cv2.setNumThreads(1)
    if args.trajectory and not args.spatial:
        p.error("The path study requires spatial controls")
    if args.spatial and not args.motion:
        p.error("Spatial weights require motion controls")
    if args.motion:
        if args.plain or args.smoke:
            p.error("Motion controls require full cuts")
        from .cut_motion import Pair, motion

        owner, experiment = Pair, motion
    data = [shifted(d, 0) for d in cases()]
    sustained = args.trajectory == "sustained"
    if sustained:
        from .tangent import HELD, sustained_spans

        data = [
            dict(d, who=who, key=d["key"][:-6] + who, seed=d["seed"] + 51373)
            for d, who in zip(data, HELD, strict=True)
        ]
        spans = [sustained_spans(pcm(d)[: -96 * FS], FS) for d in data]
    else:
        spans = [positions(d) for d in data]
    if any(spans[i] != spans[i + 1] for i in range(0, len(spans), 2)):
        raise ValueError("Mismatched audio across portraits")
    if args.confirm_motion:
        for d in data:
            d["seed"] += 82331
            configure_reference(d["who"])
    if args.verify_only:
        print("Audio ready", spans)
        return
    f.write(
        "protocol.json",
        {
            **vars(args),
            "spans": spans,
            "cases": [(d["key"], d["seed"] + 40731) for d in data],
            "sources": {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        },
    )
    b = f.start()
    from contextlib import nullcontext

    tasks = ThreadPoolExecutor(max_workers=5) if args.confirm_motion else nullcontext()
    with f.sampler(b, 2), tasks as pool:
        if sustained:
            open_portrait(b, data[0]["who"], data[0]["seed"], include_heldout=True)
        else:
            f.fresh(b, data[0]["who"], data[0]["seed"])
        engine = streaming(args)
        engine.save_eight = not args.plain
        _, prep = f.timed(engine.prime, b)
        quarter = None
        if not args.plain:
            # Same H100, no second set of weights.
            quarter, other = f.timed(suffix_engine, b, args)
            prep += other
        print("primed", prep, torch.cuda.max_memory_allocated(), flush=True)
        n = 0
        before = thermal.sample()
        for i, d in enumerate(data[:1] if args.smoke else data):
            d["seed"] += 40731
            h, opts = prepared(b, d)
            wave = pcm(d)
            extra = {"trajectory": args.trajectory} if args.trajectory else {}
            if args.code_anchor:
                extra.update(anchor_code=True, solve_joins=args.solve_joins)
            if args.spatial:
                from phase3.lip_attention import location

                extra["region"] = location(d["who"])

            if args.confirm_motion:
                extra.update(readouts=configure_reference(d["who"]), pool=pool)
            for j, place in enumerate(spans[i]):
                if args.smoke and j:
                    break
                for phase in (0, 16) if (i + j) % 2 == 0 else (16, 0):
                    case = {"key": d["key"], "phase": phase, "index": j, "tick": place}
                    if not n:
                        r, chunk = material(
                            b, h, opts, engine, wave, place, phase, sustained=sustained
                        )
                        _value, tail = send(r, chunk)
                        if tail is not None:
                            r.repair(tail, quarter)
                        del r, tail
                    r, chunk = material(
                        b,
                        h,
                        opts,
                        engine,
                        wave,
                        place,
                        phase,
                        owner,
                        sustained=sustained,
                    )
                    result = experiment(
                        r, chunk, quarter, case, smoke=args.smoke, **extra
                    )
                    del r
                    f.append("trials.jsonl", result)
                    n += 1
                    print(
                        n,
                        case,
                        result["service"],
                        result.get("repair"),
                        f.check_temp(),
                        flush=True,
                    )
                    time.sleep(0.55)
        f.write(
            "complete.json",
            {
                "rows": n,
                "prime_ms": prep,
                "thermal_us": thermal.verify(before, thermal.sample()),
                "counts": engine.stats(),
                "alternate": quarter.stats() if quarter else {},
            },
        )


if __name__ == "__main__":
    main()
