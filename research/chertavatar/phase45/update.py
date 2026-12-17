"""Refresh acoustic tokens as actual wall time elapses during a paired render.

This is a test of a 1x live-like PCM release with no posting jitter. Nothing
reads the next packet at dispatch. Keep committed K/V slots and return the
same audio samples in every condition. Never wait for an incremental release.
"""

import time
from dataclasses import replace
from unittest.mock import patch

import fixed as f
import numpy as np
import torch

from .arrival import Arrivals, initial
from .sequence import FS


def encode(b, pcm):
    from ltx_core.types import Audio
    from realtime.gpu import avatarforever as worker

    if len(b.audio_left) != 32 * FS or len(pcm) != 39 * FS:
        raise ValueError("A steady state audio prefix is required")
    x = np.concatenate((b.audio_left, pcm))
    w = torch.from_numpy(x.astype("f") / 32768).to(b.device)
    coded = worker.encode_audio(
        Audio(w[None, None].repeat(1, 2, 1), 48000), b.modules.audio_encoder
    )
    return coded[:, :, 39:71].contiguous()


class Progressive:
    def __init__(self, b, admit):
        self.b = b
        self.offer = admit
        self.last = None
        self.target = None
        self.updated = 0

    def denoise(self, fn):
        def create(*args, **kwargs):
            old = fn(*args, **kwargs)

            def revised(video, sound, sigmas, step, **extra):
                period = extra["audio_current_slice"]
                if step:
                    torch.cuda.synchronize()
                    now = (time.perf_counter() - self.origin) * 1000
                else:
                    now = 0.0
                if self.offer.offer(step, now):
                    samples = self.offer.packet()
                    tail = np.zeros(39 * FS, dtype=np.int16)
                    edge = self.offer.side * FS
                    tail[:edge] = self.previous
                    tail[edge : edge + len(samples)] = samples
                    self.last = encode(self.b, tail)
                    self.target = (
                        self.b.pipeline.pipeline_components.audio_patchifier.patchify(
                            self.last
                        )
                    )
                    self.updated += 1
                    current = sound.latent[:, period]
                    if current.shape != self.target.shape or current.shape[1] != 32:
                        raise ValueError("Audio patchifier contract changed")
                    if self.offer.name == "check" and not torch.equal(
                        current, self.target
                    ):
                        raise ValueError("Audio loopback changed sound tokens")
                if self.target is not None:
                    # The rows at the beginning of a suffix are committed.
                    # Selection inside window_attention reads only the active ones.
                    z = sound.latent.clone()
                    z[:, period] = self.target
                    sound = replace(sound, latent=z, clean_latent=z)
                return old(video, sound, sigmas, step, **extra)

            return revised

        return create

    def render(self, r, chunk, *, dispatch=None, epoch=2, profile=None, stop=None):
        from realtime.gpu import avatarforever as worker

        original = f.gen
        self.previous = r.cursor.pcm.copy()
        if len(self.previous) != FS * self.offer.side:
            raise RuntimeError("Checkpoint does not match side")

        def make(b, a):
            result = original(b, a)
            if self.last is not None:
                if self.last.shape != b.previous[1].shape:
                    raise ValueError("Audio output contract changed")
                if self.offer.name == "check" and not torch.equal(
                    b.previous[1], self.last
                ):
                    raise ValueError("Roundtrip changed committed audio")
                b.previous = (b.previous[0], self.last.clone())
            return result

        self.origin = time.perf_counter()
        with (
            patch.object(f, "gen", make),
            patch.object(
                worker,
                "simple_denoising_func",
                self.denoise(worker.simple_denoising_func),
            ),
        ):
            forward = dispatch if dispatch is not None else r.render
            out = forward(chunk, epoch, profile, stop=stop)
        if len(self.offer.offsets) != 4:
            raise ValueError("Expected all four evaluations")
        return out


def pair(r, cp, x, i, name):
    r.restore(cp)
    rows = []
    frames = []
    times = []
    for side in (0, 16):
        tick = 32 * i + side
        r.look = initial(name, side)

        def read(n, pos=tick):
            return x[pos * FS : (pos + n) * FS]

        budget = Arrivals(name, side, read)
        chunk = budget.packet()
        if (
            name.startswith("fixed")
            or name == "plain"
            or name.startswith("front")
            and side
        ):
            y, ms = f.timed(r.render, chunk, 2, None)
            starts = [r.look] * 4
            arrival = []
            updated = 0
        else:
            p = Progressive(r.b, budget)
            y, ms = f.timed(p.render, r, chunk)
            starts = budget.offsets
            arrival = budget.elapsed
            updated = p.updated
        if not np.array_equal(
            r.b.audio_left[-16 * FS :] if side else r.cursor.pcm, chunk[: 16 * FS]
        ):
            raise RuntimeError("Window changed the committed sample sequence")
        rows.append(
            {
                "side": side,
                "available": starts,
                "render_stages": arrival,
                "refreshes": updated,
            }
        )
        frames.append(y)
        times.append(ms)
    if r.cursor.position != (f.START + 32 * (i + 1)) * FS or r.cursor.kv:
        raise ValueError("Invalid checkpoint at end of block")
    return np.concatenate(frames), *times, rows
