"""Replay one matched pair using the existing offline AvatarForever renderer."""

import argparse
import json
import subprocess
import time
import wave
from contextlib import nullcontext
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np


def packets(backend, pcm, split, blocks):
    """Advance only the committed branch, with the same seven-frame lookahead."""
    import fixed as f
    from realtime.contracts import AudioChunk

    if split:
        from ..phase2.resident import SessionBank
        from ..phase2.stream import Edge, Request

        owner = object()
        bank = SessionBank(backend, owner, 7)
        parent = Edge(0, 0)
    for i in range(2 * blocks - 1 if split else blocks):
        if split:
            start = parent.position
            end = start + (16 if i else 25) * f.FS
            samples = pcm[start:end]
            chunk = AudioChunk(
                "reply" if samples.any() else "idle",
                1,
                start,
                samples,
                len(samples),
                pcm[end : end + 7 * f.FS],
            )
            child = Edge(i + 1, end)
            request = Request(owner, parent, (child,), (parent,), stop=f.CANCEL)
            t = time.perf_counter()
            frames = bank.render(chunk, request)[0].frames
            parent = child
        else:
            chunk = f.audio(backend, pcm)
            t = time.perf_counter()
            frames = backend.generate(chunk, f.CANCEL).frames
        yield frames, (time.perf_counter() - t) * 1000


def render(backend, args, pcm, mask, use_mix):
    import fixed as f
    from inputs import ROOT

    from .mix import opening_mix

    backend.seed = args.seed
    backend.open_session(args.portrait)
    preview = backend.listening.preview
    mix = opening_mix(backend, mask) if use_mix else nullcontext()
    name = "mixed" if use_mix else "baseline"
    target = ROOT / (name + ".mkv")
    command = [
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
        f"{f.WIDTH}x{f.HEIGHT}",
        "-r",
        "25",
        "-i",
        "-",
        "-i",
        str(args.audio),
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-t",
        str((args.blocks * 32 - 7) / 25),
        "-c:v",
        "libx264rgb",
        "-preset",
        "ultrafast",
        "-crf",
        "0",
        "-threads",
        "3",
        "-c:a",
        "pcm_s16le",
        str(target),
    ]
    times = []
    # Fix the speaking profile in both arms, including silent intervals.
    with (
        patch.object(
            backend.listening,
            "preview",
            lambda audio: replace(preview(audio), profile="speaking"),
        ),
        mix,
        subprocess.Popen(command, stdin=subprocess.PIPE) as writer,
    ):
        for i, (frames, ms) in enumerate(
            packets(backend, pcm, args.packet == 16, args.blocks)
        ):
            count = args.packet if i else 25
            if (
                frames.shape != (count, f.HEIGHT, f.WIDTH, 3)
                or frames.dtype != np.uint8
            ):
                raise ValueError("Unexpected renderer output")
            times.append(ms)
            writer.stdin.write(frames.tobytes())
    if writer.returncode:
        raise subprocess.CalledProcessError(writer.returncode, command)
    return {"render_ms": times, "rng_sha256": f.hasharr(backend.generator.get_state())}


def checked_adapter(f):
    # This replay always uses two steps, even for job names that skip the
    # adapter check in the shared four-step research loader.
    actual = f.sha(f.AP)
    if actual != f.ADAPTER:
        raise ValueError("Unexpected two-step adapter")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portrait", type=Path)
    parser.add_argument("mask", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--packet", type=int, choices=(16, 32), default=16)
    parser.add_argument("--blocks", type=int, default=48)
    parser.add_argument("--seed", type=int, default=12029)
    args = parser.parse_args()
    if args.packet == 16 and args.seed != 12029:
        parser.error("The checkpoint bank fixes its seed to 12029")
    if args.blocks < 3:
        parser.error("Need opening, recent and current blocks")
    if args.packet == 16 and find_spec("livekit") is None:
        parser.error(
            "16-frame replay requires livekit==1.2.0 in the renderer environment"
        )

    import fixed as f
    from inputs import ROOT

    with wave.open(str(args.audio), "rb") as audio:
        if audio.getparams()[:3] != (1, 2, 48000):
            parser.error("Expected 48 kHz mono signed 16-bit PCM")
        size = args.blocks * 32 * f.FS
        pcm = np.frombuffer(audio.readframes(size), dtype="<i2")
        if len(pcm) != size:
            parser.error(f"Need {size} samples including lookahead")
    with np.load(args.mask) as data:
        if data["portrait"].item() != f.sha(args.portrait):
            parser.error("Mask belongs to a different portrait")
        mask = data["keep"]
    if mask.dtype != bool or mask.shape != (f.HEIGHT // 32, f.WIDTH // 32):
        parser.error("Wrong mask for this resolution")
    adapter_sha = checked_adapter(f)
    ROOT.mkdir(parents=True, exist_ok=False)
    backend = f.start()
    with f.sampler(backend, 2):
        baseline = render(backend, args, pcm, mask, False)
        mixed = render(backend, args, pcm, mask, True)
    if baseline["rng_sha256"] != mixed["rng_sha256"]:
        raise ValueError("Unmatched random streams")
    report = {
        "steps": 2,
        "adapter_sha256": adapter_sha,
        "seed": args.seed,
        "packet": args.packet,
        "grid": [f.WIDTH, f.HEIGHT],
        "audio_sha256": f.sha(args.audio),
        "portrait_sha256": f.sha(args.portrait),
        "mask_sha256": f.sha(args.mask),
        "baseline": baseline,
        "mixed": mixed,
    }
    (ROOT / "pair.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
