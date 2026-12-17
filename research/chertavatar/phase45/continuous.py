"""One uninterrupted mixed-cue stream from portrait load through x264 drain.

This is the Chert streaming implementation, not the authors' offline CLI.
Use the same raw input and grid as the 2001-frame study. Include the cold
history prefix and compute the final *full* block even if only part is due.
Warmed model/graph, ready text, no network, unpaced by default. The stock worker
and the optimized whole-block implementation must agree *before* compression.
"""

import argparse
import hashlib
import json
import subprocess
import time
import wave

import numpy as np


def starts(frames):
    if frames < 89:
        raise ValueError("Need at least the initial prefix")
    return [0, *range(25, frames, 32)]


def pad(pcm, frames):
    ticks = starts(frames)[-1] + 32 + 7
    if pcm.shape != (frames * 1920,) or pcm.dtype != np.int16:
        raise ValueError("Expected mono 48 kHz signed PCM")
    return np.pad(pcm, (0, ticks * 1920 - len(pcm)))


def ffmpeg(root, w, h):
    return [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        "25",
        "-i",
        "pipe:0",
        "-i",
        str(root / "source.wav"),
        "-c:v",
        "libx264",
        "-crf",
        "22",
        "-preset",
        "fast",
        "-threads",
        "6",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(root / "loop.mp4"),
    ]


def movie_record(src):
    """Allow decoded quality and state checks even for a thermally ineligible movie."""
    good, bad = src / "complete.json", src / "rejected.json"
    if good.is_file() == bad.is_file():
        raise ValueError("Expected one movie manifest")
    meta = json.loads((good if good.is_file() else bad).read_text())
    heat = meta.get("thermal", {"SW": 0, "HW": 0})
    if (
        set(heat) != {"SW", "HW"}
        or any(not isinstance(v, int) or v < 0 for v in heat.values())
        or any(heat.values()) != bad.is_file()
    ):
        raise ValueError("Inconsistent thermal record")
    return meta


def matches(src, cfg):
    ref = movie_record(src)
    for name in ("portrait", "geometry", "seed", "image", "wave", "frames"):
        if ref[name] != cfg[name]:
            raise ValueError(f"Unmatched comparison: {name}")
    if ref["method"] != "native" or cfg["method"] != "whole":
        raise ValueError("Use only for an independent native vs whole pair")
    return list(map(json.loads, (src / "stream.jsonl").read_text().splitlines()))


def main():
    from realtime import geometry

    p = argparse.ArgumentParser()
    p.add_argument("geometry", choices=["512x384", "640x480", "768x512", "768x576"])
    p.add_argument("method", choices=["native", "whole", "fast"])
    p.add_argument("--frames", type=int, choices=[145, 2001], default=2001)
    p.add_argument("--portrait", choices=["call02", "call07"], default="call07")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--compare")
    p.add_argument("--lowmem", action="store_true")
    p.add_argument("--resident", action="store_true")
    p.add_argument("--trim", action="store_true")
    p.add_argument("--serial", action="store_true")
    p.add_argument("--realtime-slots", action="store_true")
    args = p.parse_args()
    if args.lowmem and args.resident or args.trim and args.method != "fast":
        raise ValueError("Contradictory controls")
    w, h = map(int, args.geometry.split("x"))
    geometry.WIDTH, geometry.HEIGHT = w, h

    import fixed as f
    import torch
    from inputs import digest

    from phase3 import thermal
    from phase3.waveform import waveform
    from phase4.deferred import install

    from .baseline import digest as identity
    from .baseline import engine, measure, pose, solver

    if (f.WIDTH, f.HEIGHT) != (w, h):
        raise ValueError("Resolution was fixed before initialization")
    image = f.REPO / "realtime" / "demo-avatars" / (args.portrait + ".png")
    src = f.ROOT / "source.wav"
    samples = waveform(64)[: args.frames * 1920]
    with wave.open(str(src), "wb") as audio:
        audio.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        audio.writeframes(samples.astype("<i2", copy=False).tobytes())
    pcm = pad(samples, args.frames)
    cfg = dict(**vars(args), wave=digest(src), image=digest(image))
    expected = matches(f.ROOT.parent / args.compare, cfg) if args.compare else None
    f.write("protocol.json", cfg)
    b = f.start()
    marks = starts(args.frames)
    reports = []
    with torch.inference_mode(), solver(b, 4):
        g = None
        pre, _, _ = pose(b, "call02", 314091)
        if args.method != "native":
            drop = ("cue_cache", "swap_cues", "normalized_text") if args.lowmem else ()
            split = args.method == "fast"
            g = engine(
                b, drop, 16 if split else 32, serial=args.serial, resident=args.resident
            )
            if split:
                install(g)
                g.defer_prefix = True
        measure(b, pre, pcm, 0, args.method, g, trim=args.trim)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        counter = thermal.sample()
        b.seed = args.seed
        tic = time.perf_counter()
        b.open_session(image)
        loaded = time.perf_counter() - tic
        with subprocess.Popen(ffmpeg(f.ROOT, w, h), stdin=subprocess.PIPE) as proc:
            for k, t in enumerate(marks):
                clock = {}
                if args.realtime_slots and t >= 89:
                    # Do not move the epoch if we fall behind. Include copies,
                    # hashing and x264 backpressure at every steady boundary.
                    if t == 89:
                        epoch = time.perf_counter()
                    at = epoch + (t - 89) / 25
                    wait = at - time.perf_counter()
                    if wait > 0:
                        time.sleep(wait)
                    clock = {"slot": at - tic, "begin": time.perf_counter() - tic}
                if t < 89:
                    before = time.perf_counter()
                    y = f.gen(b, f.audio(b, pcm, epoch=2)).frames
                    state = f.take(b)
                    torch.cuda.synchronize()
                    event = {"ms": 1000 * (time.perf_counter() - before)}
                else:
                    # Native feed positions are relative to the end of the
                    # 89-tick prefix. Renderer slices a fresh PCM window.
                    if args.method == "native":
                        state, y, event = measure(
                            b, state, pcm[89 * f.FS :], t - 89, "native", None
                        )
                    else:
                        state, y, event = measure(
                            b, state, pcm, t, args.method, g, trim=args.trim
                        )
                if state[0] != (t + len(y)) * 1920 or y.shape != (
                    25 if not t else 32,
                    h,
                    w,
                    3,
                ):
                    raise ValueError("Broken cadence")
                take = min(args.frames - t, len(y))
                row = {
                    "start": t,
                    "take": take,
                    "sha": f.hasharr(y),
                    "state": identity(state),
                    **clock,
                    **event,
                }
                if expected is not None and any(
                    row[j] != expected[k][j] for j in ("start", "take", "sha", "state")
                ):
                    raise ValueError(("Native clock or pixels changed", t))
                proc.stdin.write(np.ascontiguousarray(y[:take]).tobytes())
                row["until_pipe"] = time.perf_counter() - tic
                reports.append(row)
                if k % 8 == 0:
                    print(k, t, take, row["until_pipe"])
            proc.stdin.close()
            if proc.wait(timeout=60):
                raise ValueError("Encoder failed")
        elapsed = time.perf_counter() - tic
        after = thermal.sample()
        change = {k: after[k] - counter[k] for k in counter}
        for record in reports:
            f.append("stream.jsonl", record)
        cfg.update(
            peak=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
            thermal=change,
        )
    target = f.ROOT / "loop.mp4"
    packet = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,nb_read_frames,width,height,r_frame_rate,duration",
                "-count_frames",
                "-of",
                "json",
                str(target),
            ]
        )
    )["streams"]
    video, sound = packet
    if (
        video["codec_type"] != "video"
        or video["width"] != w
        or video["height"] != h
        or int(video["nb_read_frames"]) != args.frames
        or video["r_frame_rate"] != "25/1"
        or sound["codec_type"] != "audio"
        or abs(float(sound["duration"]) - args.frames / 25) > 0.04
        or sum(v["take"] for v in reports) != args.frames
        or (expected is not None and len(expected) != len(reports))
    ):
        raise ValueError("Invalid delivery")
    costs = np.array([r["ms"] for r in reports])
    cfg.update(
        blocks=len(reports),
        clock=elapsed,
        fps=args.frames / elapsed,
        load=loaded,
        first_rgb=reports[0]["until_pipe"],
        active=costs.sum() / 1000,
        p50=np.median(costs[3:]).item(),
        p95=np.quantile(costs[3:], 0.95).item(),
        exact=len(reports) if expected is not None else None,
        movie=digest(target),
        sha=hashlib.sha256("".join(v["sha"] for v in reports).encode()).hexdigest(),
    )
    if any(change.values()):
        # Preserve failed, fully decoded movies for defect inspection.
        # No qualification record or acceptance by downstream reports.
        f.write("rejected.json", cfg)
    thermal.verify(counter, after)
    f.write("complete.json", cfg)
    print(cfg)


if __name__ == "__main__":
    main()
