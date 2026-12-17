"""Checkpoint an unfinished AvatarForever block on the single GPU owner.

The backend still denoises a native window. The first pass sees only arrived
samples. Each later pass restores the block-entry state, evaluates only the
new tokens against a private, immutable prefix, and decodes contiguous latents.
No extra timesteps enter the media stream.
"""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from unittest.mock import patch

import fixed as f
import history
import numpy as np
import torch
from realtime.contracts import AudioChunk

from . import RenderAborted, video_block_tokens

FS = f.FS
BLOCK = 32
NATIVE_LOOK = 7
VIDEO_TOKENS = video_block_tokens(f.WIDTH, f.HEIGHT)


@dataclass(frozen=True)
class Checkpoint:
    """Only the owning GPU thread can restore this. Branches share read-only tensors."""

    session: object
    state: tuple
    pcm: np.ndarray
    cache: object = None
    kv: dict | None = None
    latents: tuple | None = None
    prepared_profile: str | None = None
    decoder_context: object = None
    decoder_draft: object = None  # Private support only. Never enters KV projections.

    @property
    def position(self):
        return self.state[0] + len(self.pcm)


@contextmanager
def window_attention(
    b, prior, size, saved, stop=None, *, engine=None, video_tokens=VIDEO_TOKENS
):
    """Operate in native positions, even for quarter blocks.

    Upstream's first evaluation fills the per-block AR cache. Later evaluations
    see history plus current keys. Insert the prefix after history, preserving
    per-step and per-path keys. Never consume a checkpoint during speculative work.
    """
    model = b.modules.transformer.velocity_model
    process = getattr(model, history.PROCESS)
    offset = len(prior.pcm) // FS
    held = min(prior.state[1], 2)
    # A private experiment can query extra temporary rows while committing
    # only size ticks. No extra PCM enters the encoder. The prefix bound
    # below must continue to use size, never the evaluated width.
    extent = getattr(engine, "query_extent", None)
    queried = extent(offset, size) if extent else size
    if not size <= queried <= BLOCK - offset or queried % 8:
        raise ValueError("Queries must cover the edit and stay inside the block")
    step = -1
    source, target, active = prior.kv, saved, None
    used = set()

    def select(args, n):
        assert args.ar_current_slice == slice(held * n, (held + 1) * n)
        start = held * n + offset * n // BLOCK
        return replace(
            args, ar_current_slice=slice(start, start + queried * n // BLOCK)
        )

    def scatter(args, n):
        current = slice(offset * n // BLOCK, (offset + queried) * n // BLOCK)

        def expand(x):
            output = x.new_zeros((x.shape[0], n, *x.shape[2:]))
            output[:, current] = x
            return output

        return replace(
            args, x=expand(args.x), embedded_timestep=expand(args.embedded_timestep)
        )

    def execute(video, audio, perturbations, ar_feature_cache):
        nonlocal step
        step += 1
        if offset:
            assert ar_feature_cache.populated
            video, audio = select(video, video_tokens), select(audio, 32)

        def run(video, audio, cache, prefix, result):
            nonlocal source, target, active
            source, target, active = prefix, result, cache
            used.clear()
            out = process(
                video=video,
                audio=audio,
                perturbations=perturbations,
                ar_feature_cache=cache,
            )
            policy = getattr(engine, "sound_reuse", None)
            count = len(model.transformer_blocks) * len(history.MAP)
            if policy is not None:
                if size != BLOCK or offset or stop is not None:
                    raise ValueError(
                        "Sound reuse applies only to complete offline blocks"
                    )
                missing = {(step, i) for i in range(count)} - used
                if missing != policy.absent(step):
                    raise ValueError("Unexpected solver paths in the sound reuse study")
            else:
                assert len(used) == count
            return out

        args = (video, audio, ar_feature_cache, prior.kv, saved)
        if engine is None:
            v, a = run(*args)
        else:
            v, a = engine.execute(step, run, stop, *args)
        return (scatter(v, video_tokens), scatter(a, 32)) if offset else (v, a)

    def wrap(fn, n, index):
        # The original replay map records the 512-wide layout. Only paths
        # with video keys change width at a larger spatial token count.
        if n == 768:
            n = video_tokens

        def attend(q, k, v, heads, mask=None):
            if stop is not None and stop.is_set():
                raise RenderAborted
            key = (step, index)
            assert key not in used
            used.add(key)
            left = held * n
            width = queried * n // BLOCK
            # The fast splice assumes a prefix at least as long as the query.
            splice = (
                getattr(engine, "splice", None) if offset and queried == size else None
            )
            combined = (
                splice(active, key, left, width, k, v, source[key]) if splice else None
            )
            if combined is None:
                if engine is not None:
                    q, k, v = engine.prepare(active, key, left, q, k, v)
                if offset:
                    assert k.shape[1] == left + width
                    ka, va = source[key]
                    k = torch.cat((k[:, :left], ka, k[:, left:]), 1)
                    v = torch.cat((v[:, :left], va, v[:, left:]), 1)
                else:
                    assert k.shape[1] == (held + 1) * n
            else:
                k, v = combined
            if offset:
                assert mask is None and k.shape[1] == left + offset * n // BLOCK + width
            if offset + size < BLOCK:
                bound = left + (offset + size) * n // BLOCK
                target[key] = tuple(x[:, left:bound].clone() for x in (k, v))
            elif offset == size == 16 and getattr(engine, "save_eight", False):
                # Interruption experiment. The first 16 are already in prior.kv.
                # Record only the *next* eight for an optional repair at tick 24.
                pivot = left + width
                target[key] = tuple(
                    x[:, pivot : pivot + width // 2].clone() for x in (k, v)
                )
            # Only the research renderer can select a dense video kernel.
            implementation = (
                getattr(engine, "dense_video", None) if index % 4 == 0 else None
            )
            if implementation is None:
                y = fn(q, k, v, heads, mask)
            else:
                y = implementation(fn, q, k, v, heads, mask)
            if engine is not None and engine.enhance is not None:
                y = engine.enhance(key, q, k, v, heads, y)
            return y

        return attend

    with history.install(model, wrap), patch.object(model, history.PROCESS, execute):
        yield
    assert step == len(b.sigmas) - 2
    if offset:
        assert len(prior.kv) == (step + 1) * len(model.transformer_blocks) * len(
            history.MAP
        )


class WindowRenderer:
    """Bounded 8/16/32 tick cursor over a warmed two- or four-step renderer."""

    # Research subclasses can change the execution strategy without duplicating
    # the transaction, cancellation, RNG or checkpoint ownership rules.
    attention = staticmethod(window_attention)

    def select_profile(self, profile):
        """Allow an offline renderer to select a cache after cue detection."""

    def decode_window(self, decoder, z, start, end, *args, **kwargs):
        return decoder(z, *args, **kwargs)

    def __init__(self, backend, step=16, look=7, *, strict=False):
        if step not in (8, 16, 32) or look not in (0, 3, 7):
            raise ValueError("Unsupported stride or lookahead")
        if backend.chunk_index < (2 if strict else 1) or len(backend.sigmas) not in (
            3,
            5,
        ):
            raise ValueError("Need a warmed two- or four-step renderer")
        self.b = backend
        self.reference = backend.reference
        self.step, self.look, self.strict = step, look, strict
        self.session = object()
        self.cursor = self._boundary()

    def _boundary(self):
        return Checkpoint(self.session, f.take(self.b), np.empty(0, dtype=np.int16))

    def restore(self, checkpoint):
        if (
            checkpoint.session is not self.session
            or self.b.reference is not self.reference
        ):
            raise ValueError("Incompatible checkpoint")
        f.put(self.b, checkpoint.state)
        self.cursor = checkpoint

    def retained_bytes(self):
        """Logical size in bytes of the step-specific prefix K/V alone."""
        return sum(
            t.numel() * t.element_size()
            for pair in (self.cursor.kv or {}).values()
            for t in pair
        )

    def prefill(self, profile):
        """Prepare strict history before any current-block samples are available."""
        p = self.cursor
        if not self.strict or len(p.pcm) or p.cache is not None:
            raise ValueError("Prefill needs an empty strict boundary")
        self.restore(p)
        quiet = np.zeros((BLOCK + NATIVE_LOOK) * FS, np.int16)
        chunk = AudioChunk(
            "prefill",
            0,
            p.position,
            quiet[: BLOCK * FS],
            BLOCK * FS,
            quiet[BLOCK * FS :],
        )
        prepared, _ = history.precompute(self.b, p.state, chunk, profile)
        self.cursor = replace(p, cache=prepared, prepared_profile=profile)

    def render(self, observed, epoch, profile, *, idle_pair=False, stop=None):
        """Commit one segment to this cursor. Call restore to choose another branch."""
        b = self.b
        p = self.cursor
        if p.prepared_profile is not None and p.prepared_profile != profile:
            raise ValueError("A different prompt invalidates the prepared history")
        if b.reference is not self.reference or (
            profile is not None and profile not in b.prompt_contexts
        ):
            raise ValueError("Stale reference or unknown prompt")
        if observed.dtype != np.int16 or observed.shape != (
            (self.step + self.look) * FS,
        ):
            raise ValueError("Expected exactly one window with bounded PCM lookahead")
        if idle_pair and (self.step != 16 or len(p.pcm) or np.any(observed)):
            raise ValueError(
                "Only a fresh all-idle block can offer an alternative suffix"
            )
        self.restore(p)
        start = len(p.pcm) // FS
        end = start + self.step
        total = np.zeros((BLOCK + NATIVE_LOOK) * FS, dtype=np.int16)
        total[: start * FS] = p.pcm
        total[start * FS : (end + self.look) * FS] = observed
        audio = AudioChunk(
            "window",
            epoch,
            p.state[0],
            total[: BLOCK * FS],
            BLOCK * FS,
            total[BLOCK * FS :],
        )
        # An explicit cue ablation uses the existing quiet/onset policy on
        # this packet alone. No later waveform can select the current cue.
        automatic = profile is None
        if automatic:
            cue = b.listening.preview(
                replace(
                    audio, pcm=observed[: self.step * FS], valid_samples=self.step * FS
                )
            )
            profile = cue.profile
        else:
            cue = replace(b.listening.preview(audio), profile=profile)
        self.select_profile(profile)
        kv = {}
        cache = p.cache
        if cache is None:
            if self.strict:
                blank = replace(
                    audio,
                    pcm=np.zeros_like(audio.pcm),
                    lookahead=np.zeros_like(audio.lookahead),
                )
                cache, _ = history.precompute(b, p.state, blank, profile)
            else:
                cache = history.worker.ARFeatureCache()
                prepare = getattr(self, "checkpoint_buffers", None)
                if prepare is not None:
                    cache, kv = prepare(cache, kv)
        decoder = history.worker.decode_video

        def decode(z, *args, **kwargs):
            if stop is not None and stop.is_set():
                raise RenderAborted
            if start:
                z = z.clone()
                z[:, :, 4 : 4 + start // 8].copy_(p.latents[0])
            yield from self.decode_window(
                decoder, z, start, BLOCK if idle_pair else end, *args, **kwargs
            )

        try:
            with (
                self.attention(b, p, self.step, kv, stop),
                patch.object(b.listening, "preview", lambda _: cue),
                patch.object(history.worker, "decode_video", decode),
                patch.object(history.worker, "ARFeatureCache", lambda: cache),
            ):
                batch = f.gen(b, audio)
            if start:
                for z, left in zip(b.previous, p.latents, strict=True):
                    z[:, :, : left.shape[2]].copy_(left)
            if end == BLOCK:
                self.cursor = self._boundary()
            else:
                left = tuple(
                    x[:, :, :n].clone()
                    for x, n in zip(b.previous, (end // 8, end), strict=True)
                )
                # The sampler rewinds to the native block entry, but a cue
                # tracks committed segments. Retain its count on this branch
                # only. Without it both halves would see the same onset count.
                entry = (*p.state[:-1], cue) if automatic else p.state
                self.cursor = Checkpoint(
                    self.session, entry, total[: end * FS].copy(), cache, kv, left
                )
                if idle_pair:
                    # Both branches come from the same idle-only evaluation. This
                    # second packet is optional. Restoring cursor discards it.
                    end_state = self._boundary()
                    f.put(b, p.state)
                    return batch.frames[:16].copy(), batch.frames[16:].copy(), end_state
                f.put(b, p.state)
            assert self.cursor.position == p.position + self.step * FS
            return batch.frames[start:end].copy()
        except BaseException:
            self.restore(p)
            raise
