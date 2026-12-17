"""Run the checkpoint, accelerated equivalent and optional light control on one WAV.

No saved conversations, external speech API or training data. A new job
directory owns both private movies. This test has no real-time receiver.
"""

import os
import tempfile
import wave
from pathlib import Path

import numpy as np

RATE = 48_000
STEP = RATE // 25
LEAD = 16
TRAIL = 16
LOOK = 7
MAX_SECONDS = 16


def signal(path):
    """Preserve every source sample, pad to complete 32-tick comparisons."""
    with wave.open(str(path), "rb") as clip:
        if (
            (clip.getframerate(), clip.getsampwidth(), clip.getnchannels())
            != (RATE, 2, 1)
            or clip.getcomptype() != "NONE"
            or not RATE // 4 <= clip.getnframes() <= MAX_SECONDS * RATE
        ):
            raise ValueError("Use 0.25–16 seconds of mono 48 kHz PCM16 WAV")
        pcm = np.frombuffer(clip.readframes(clip.getnframes()), dtype="<i2")
        if len(pcm) != clip.getnframes() or not np.any(pcm):
            raise ValueError("Truncated or entirely silent audio")
    ticks = (LEAD + (len(pcm) + STEP - 1) // STEP + TRAIL + 31) // 32 * 32
    x = np.zeros((ticks + LOOK) * STEP, dtype="<i2")
    x[LEAD * STEP : LEAD * STEP + len(pcm)] = pcm
    return x, ticks, len(pcm)


def compare_cycle(calls, order):
    """Return to the initial portrait after every other one, with the same seed."""
    if (
        len(calls) != len(order)
        or [x["portrait"] for x in calls] != order
        or len(set(order)) != len(order) - 1
        or order[0] != order[-1]
    ):
        raise ValueError("Incomplete cross-call sequence")
    for mode in ("previous", "combined"):
        if len({x[mode] for x in calls[:-1]}) != len(order) - 1:
            raise ValueError("Duplicate outputs across distinct portraits")
        if calls[0][mode] != calls[-1][mode]:
            raise ValueError("Returning to the original portrait changed the render")


def packet_costs(milliseconds):
    """Pair actual consecutive halves before summarizing each 32-tick cost."""
    times = np.asarray(milliseconds, dtype=float)
    if (
        times.ndim != 1
        or not len(times)
        or len(times) % 2
        or not np.isfinite(times).all()
        or (times <= 0).any()
    ):
        raise ValueError("Expected positive paired half-window costs")
    blocks = times.reshape(-1, 2).sum(1)
    return {
        "half_ms": times.tolist(),
        "late": int((times > 640).sum()),
        "block_p50_ms": float(np.median(blocks)),
        "block_p95_ms": float(np.quantile(blocks, 0.95)),
    }


def raw_stats(rgb):
    """Summarize the entire pre-codec stream, without resizing or unbounded scratch."""
    level, detail = [], []
    for at in range(0, len(rgb), 16):
        luma = rgb[at : at + 16].astype(np.float32) @ np.asarray(
            [0.2126, 0.7152, 0.0722], dtype=np.float32
        )
        level.extend(luma.mean((1, 2), dtype=np.float64))
        detail.extend(
            0.5
            * sum(
                np.abs(np.diff(luma, axis=axis)).mean((1, 2), dtype=np.float64)
                for axis in (1, 2)
            )
        )
    return {
        "step95": float(np.quantile(np.abs(np.diff(level)), 0.95)),
        "steps": [None, *np.abs(np.diff(level)).round(6).tolist()],
        "detail": float(np.median(detail)),
    }


def main():
    import argparse

    import fixed as f
    import torch
    from research.chertavatar.phase2.proof import compare
    from research.chertavatar.phase2.windows import WindowRenderer

    from .appearance import Calibrate
    from .engine import Renderer
    from .graphs import streaming, streaming_options
    from .rollout import PORTRAITS, calibrate_exposure, open_portrait, packet
    from .score_review import write

    parser = argparse.ArgumentParser()
    streaming_options(parser)
    parser.add_argument(
        "--cycle",
        action="store_true",
        help="Test one graph across all calibrated portraits",
    )
    parser.add_argument(
        "--save-wide",
        action="store_true",
        help="Retain 640-wide private RGB for the independent phase experiment",
    )
    options = parser.parse_args()
    if options.save_wide and (not options.cycle or f.WIDTH != 640):
        raise ValueError("Wide RGB export requires the 640 cycle")
    portrait = os.environ.get("CHERT_PREVIEW_PORTRAIT", "call07")
    if (
        portrait not in PORTRAITS
        or f.FS != STEP
        or (f.WIDTH, f.HEIGHT) not in ((512, 384), (640, 480))
    ):
        raise ValueError("Use a calibrated 4:3 demo portrait at 512 × 384 or 640 × 480")
    source = os.environ.get("CHERT_PREVIEW_WAV")
    if not source or not Path(source).is_absolute() or not Path(source).is_file():
        raise ValueError("Set CHERT_PREVIEW_WAV to an absolute path to a short WAV")
    x, ticks, samples = signal(source)
    if not (f.ROOT.parent / "regions/complete.json").is_file():
        raise ValueError("Run the regions job in the same output directory first")
    seed = 17741
    order = [portrait]
    if options.cycle:
        order += sorted(PORTRAITS - {portrait}) + [portrait]
    f.write(
        "protocol.json",
        {
            "portrait": portrait,
            "order": order,
            "seed": seed,
            "lead": LEAD,
            "width": f.WIDTH,
            "height": f.HEIGHT,
            "samples": samples,
            "ticks": ticks,
            "waveform": f.hasharr(x),
            "options": vars(options),
        },
    )
    b = f.start()
    engine = streaming(options)

    def compare_one(person, first):
        capture = Calibrate()
        with b.modules.video_decoder.conv_norm_out.register_forward_hook(
            capture.observe
        ):
            entry, initial = open_portrait(b, person, seed)
        exposure = calibrate_exposure(person, initial, b.device, joint=True)
        setup_ms = 0.0
        if first:
            _, setup_ms = f.timed(engine.prime, b)

        costs = {}

        def render(mode):
            f.put(b, entry)
            if mode == "previous":
                r = WindowRenderer(b, 16, LOOK)
            elif mode == "exact":
                r = Renderer(b, engine=engine, trim=False, gain=0.0)
            else:
                r = Renderer(
                    b,
                    engine=engine,
                    gain=1.0,
                    appearance=capture.anchor.hook("balance"),
                    exposure=exposure,
                )
            frames, timing = [], []
            for tick in range(0, ticks, 16):
                y, ms = packet(r, x, tick, "cue")
                timing.append(ms)
                if (
                    y.shape != (16, f.HEIGHT, f.WIDTH, 3)
                    or r.cursor.position != (f.START + tick + 16) * STEP
                ):
                    raise RuntimeError("Playback timeline changed")
                frames.append(y)
            costs[mode] = packet_costs(timing)
            return np.concatenate(frames), r.cursor.state

        old, baseline = render("previous")
        full, control = render("exact")
        compare(baseline, control)
        np.testing.assert_array_equal(old, full)
        del full
        corrected, result = render("joint")
        compare(baseline, result)
        return old, corrected, setup_ms, costs

    calls = []
    with (
        torch.inference_mode(),
        f.sampler(b, 2),
        tempfile.TemporaryDirectory(dir=f.ROOT) as scratch,
    ):
        pcm = Path(scratch) / "input.s16"
        x[: ticks * STEP].tofile(pcm)

        def save(name, frames):
            return write(f.ROOT / name, frames, {"offset": 0}, pcm, cover=False)

        for i, person in enumerate(order):
            old, corrected, elapsed, costs = compare_one(person, not i)
            stats = engine.stats()
            if stats["eager"] or stats["replays"] != (i + 1) * ticks // 16 * 4:
                raise RuntimeError(
                    "Both optimized paths must run on the captured graphs"
                )
            if not i:
                setup_ms = elapsed
                shown = save("combined.mp4", corrected)
            if not i or i != len(order) - 1:
                movie = f"{person}.mp4" if options.cycle else "comparison.mp4"
                if options.cycle and (f.WIDTH == 512 or options.save_wide):
                    # Needed for the independent display filter check. No second
                    # generation, lossy re-encode of the input or microphone access.
                    np.save(f.ROOT / f"{person}.npy", corrected, allow_pickle=False)
                if save(movie, np.concatenate((old, corrected), axis=2)) != shown:
                    raise RuntimeError("Packet display clocks disagree")
            calls.append(
                {
                    "portrait": person,
                    "costs": costs,
                    "previous": f.hasharr(old),
                    "combined": f.hasharr(corrected),
                    "before": raw_stats(old),
                    "after": raw_stats(corrected),
                }
            )
            print(f"{person} verified {ticks} ticks, session {i + 1}/{len(order)}")
            del old, corrected
    if options.cycle:
        compare_cycle(calls, order)
    f.write(
        "complete.json",
        {
            "displayed": shown,
            "checkpoint_exact": True,
            "state_equal": True,
            "prime_ms": setup_ms,
            "previous": calls[0]["previous"],
            "combined": calls[0]["combined"],
            "calls": calls,
            "peak_bytes": torch.cuda.max_memory_allocated(),
            "release": False,
            **stats,
        },
    )
    print(f"Verified {ticks} model ticks and {shown} displayed pictures per movie")


if __name__ == "__main__":
    main()
