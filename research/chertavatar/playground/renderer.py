"""Run the pinned research renderer in a single owner thread."""

import io
import json
import os
import subprocess
import time
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import patch

import history
import numpy as np
import torch
from drift import history_pull
from fixed import (
    AP,
    FS,
    RELEASE,
    STUDENT_SIGMAS,
    TEACHER_SIGMAS,
    SamplerAdapter,
    feed,
    fresh,
    gen,
    put,
    start,
    take,
)
from PIL import Image
from realtime.streaming import GeneratedBatch

from pipeline import pipeline
from protocol import BLOCK, BLOCKS, restart, signals, timeline


@dataclass(frozen=True)
class RenderedBatch(GeneratedBatch):
    render_started: float


HISTORY_MODES = ("strict", "temporary", "anchor")


def steps_for(mode):
    return 4 if mode == "four" else 2


def render_joint(b, audio, cue):
    with patch.object(b.listening, "preview", lambda _: cue):
        return gen(b, audio).frames


def render_pair(b, limited, full, profile, tail, *, strict=False, anchor=False):
    """Render both halves when the full audio is already available."""
    state, kv, left = take(b), {}, []
    if strict:
        blank = replace(limited, pcm=np.zeros_like(limited.pcm))
        cache, _ = history.precompute(b, state, blank, profile)
    else:
        cache = history.worker.ARFeatureCache()
    with history_pull() if anchor else nullcontext():
        front = history.prefix(b, state, limited, kv, left, profile, cache)
        back = history.suffix(b, state, full, cache, kv, left, tail)
    return np.concatenate([front, back])


def render_block(b, pcm, t, mode, cut):
    full = feed(pcm[t * FS : (t + 39) * FS], t, BLOCK)
    cue = b.listening.preview(full)
    cut_block = cut // BLOCK * BLOCK if cut else -1
    # The natural pause in the evaluation excerpt ends near tick 39.
    if mode == "prior" and t == 0:
        cue = replace(cue, profile="quiet")
    if mode == "stop" and cut:
        if t == cut_block:
            # Follow the handoff's qual_stop.py. Never quiet a half containing speech.
            short = replace(
                feed(pcm[t * FS : (t + 23) * FS], t, 16), valid_samples=BLOCK * FS
            )
            profile = b.listening.preview(short).profile
            tail_profile = "quiet" if cut <= t + 16 else profile
            return render_pair(b, short, full, profile, tail_profile)
        if t == cut_block + BLOCK:
            assert not np.any(full.pcm)
            full = replace(full, lookahead=np.zeros_like(full.lookahead))
            cue = replace(cue, profile="quiet")
    if mode in HISTORY_MODES:
        prefix = feed(pcm[t * FS : (t + 23) * FS], t, 16)
        profile = b.listening.preview(prefix).profile
        anchor = mode == "anchor" and t in (32, restart(cut))
        with history_pull() if anchor else nullcontext():
            return history.render(b, take(b), pcm, t, profile, strict=mode == "strict")
    return render_joint(b, full, cue)


def encode(frames, h264):
    """One independently decodable block for streaming over the private tunnel."""
    packet = io.BytesIO()
    if h264:
        from fractions import Fraction

        import av

        codec = av.CodecContext.create("libx264", "w")
        codec.width, codec.height, codec.pix_fmt = 512, 384, "yuv420p"
        codec.time_base = Fraction(1, 25)
        codec.thread_count = 4
        codec.options = {
            "preset": "veryfast",
            "tune": "zerolatency",
            "crf": "20",
            "profile": "baseline",
            "level": "3.0",
        }
        for i, frame in enumerate(frames):
            image = av.VideoFrame.from_ndarray(frame, format="rgb24")
            image.pts = i
            (chunk,) = codec.encode(image)
            packet.write(chunk.size.to_bytes(4, "big"))
            packet.write(bytes(chunk))
    else:
        for frame in frames:
            image = io.BytesIO()
            Image.fromarray(frame).save(image, "JPEG", quality=78)
            packet.write(image.tell().to_bytes(4, "big"))
            packet.write(image.getbuffer())
    return packet.getvalue()


class Renderer:
    def __init__(self, repo, voice):
        self.voice = voice
        self.tracker = subprocess.Popen(
            [
                str(repo / ".venv-mouth/bin/python"),
                "-u",
                str(Path(__file__).with_name("track.py")),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
        if self.tracker.stdout.readline().strip() != b"ready":
            raise RuntimeError("Mouth tracker could not start")
        self.b = start()
        self.model = self.b.modules.transformer.velocity_model
        self.bank = SamplerAdapter.restore(AP, self.model, RELEASE).eval()
        self.initial = {}

    def select(self, steps):
        if getattr(self, "steps", None) == steps:
            return
        b = self.b
        self.bank.detach()
        if steps == 2:
            self.bank.attach(self.model)
        b.sigmas = torch.tensor(
            STUDENT_SIGMAS if steps == 2 else TEACHER_SIGMAS,
            device=b.device,
            dtype=torch.float32,
        )
        self.steps = steps

    def configure(self, steps):
        self.select(steps)
        b = self.b
        if steps not in self.initial:
            self.initial[steps] = fresh(b, "call07", 12029)
        put(b, self.initial[steps])
        torch.cuda.synchronize()

    @torch.inference_mode()
    def continuous(self, audio, mode, first, onset, last_samples):
        """Expose native output from frame zero. Never restart at a speech boundary."""
        self.select(steps_for(mode))
        b = self.b
        if first:
            b.seed = 12029
            b.reset()
        assert b.position == audio.sample_start
        begin = time.monotonic()
        # 'speaking' is the unmodified upstream PROMPT context. The research
        # loader also installs onset boosts and quiet prompts. Keep those out
        # of the baselines and change the prompt only in explicit Quiet stop.
        profile = (
            "quiet" if mode == "stop" and audio.response_id == "idle" else "speaking"
        )
        if b.chunk_index >= 2 and (
            mode in HISTORY_MODES or (mode == "stop" and last_samples)
        ):
            # As in replay.history.render, the first half sees 16 ticks + 7 lookahead.
            limited = replace(
                audio, pcm=audio.pcm.copy(), lookahead=np.zeros_like(audio.lookahead)
            )
            limited.pcm[23 * FS :] = 0
            tail = "quiet" if mode == "stop" and last_samples <= 16 * FS else profile
            frames = render_pair(
                b,
                limited,
                audio,
                profile,
                tail,
                strict=mode == "strict",
                anchor=mode == "anchor" and onset,
            )
        else:
            cue = replace(b.listening.preview(audio), profile=profile)
            frames = render_joint(b, audio, cue)
        torch.cuda.synchronize()
        return RenderedBatch(audio, frames, time.monotonic() - begin, begin)

    @torch.inference_mode()
    def _render_blocks(self, mode, cut, started):
        self.configure(steps_for(mode))
        pcm = timeline(self.voice, cut, FS)
        for i in range(BLOCKS):
            begin = time.monotonic()
            frames = render_block(self.b, pcm, i * BLOCK, mode, cut)
            torch.cuda.synchronize()
            end = time.monotonic()
            audio = pcm[i * BLOCK * FS : (i + 1) * BLOCK * FS]
            meta = {
                "ms": round(1000 * (end - begin), 1),
                "renderStartMs": round(1000 * (begin - started), 3),
                "ready": round(1000 * (end - started)),
                "blocks": BLOCKS,
            }
            yield frames, audio, meta

    def generate(self, mode, cut, started, publish):
        previous = None

        def finish(frames, audio, meta):
            nonlocal previous
            cpu = time.monotonic()
            metrics, previous = signals(frames, audio, previous)
            meta.update(metrics)
            self.tracker.stdin.write(frames.tobytes())
            self.tracker.stdin.flush()
            packet = encode(frames, False)
            meta["gaps"] = json.loads(self.tracker.stdout.readline())
            assert len(meta["gaps"]) == BLOCK
            meta["luma"] = np.round(
                np.mean(
                    frames[:, ::4, ::4, :] @ np.array([0.299, 0.587, 0.114]),
                    axis=(1, 2),
                ),
                2,
            ).tolist()
            meta["cpuStartMs"] = round(1000 * (cpu - started), 3)
            meta["cpuMs"] = round(1000 * (time.monotonic() - cpu), 3)
            publish(meta, packet)

        pipeline(self._render_blocks(mode, cut, started), finish)


def encode_live(item, previous, h264, mode):
    from scipy.signal import resample_poly

    cpu = time.monotonic()
    batch = item.batch
    audio = batch.audio
    metrics, pixels = signals(batch.frames, audio.pcm, previous)
    wave = b""
    if item.speech_samples:
        wave = (
            resample_poly(audio.pcm.astype(np.float32), 1, 2)
            .clip(-32768, 32767)
            .astype("<i2")
            .tobytes()
        )
    video = encode(batch.frames, h264)
    meta = {
        **metrics,
        "cpuLagMs": round(1000 * (cpu - batch.render_started), 3),
        "cpuMs": round(1000 * (time.monotonic() - cpu), 3),
        "mode": mode,
        "ms": round(batch.compute_seconds * 1000, 1),
        "epoch": audio.epoch,
        "start": audio.sample_start // FS,
        "frames": len(batch.frames),
        "response": item.response_start,
        "speechSamples": item.speech_samples,
        "audioSize": len(wave),
    }
    header = json.dumps(meta, allow_nan=False).encode()
    return len(header).to_bytes(4, "big") + header + wave + video, pixels
