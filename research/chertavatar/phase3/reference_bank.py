"""Reuse a session's first history group through the first solver call.

Only the anchor queries are removed. All queries for recent motion and
the active window attend to anchor, recent and current keys, in that order.
A frozen anchor cannot attend back to those queries. This is a change in
attention semantics, never an exact graph rewrite or a live worker path.
"""

from dataclasses import dataclass, replace
from unittest.mock import patch

import numpy as np
import torch

# Paths are vv, aa, va, av. Counts describe keys, not queries.
SIZES = (768, 32, 32, 768)
ACTIONS = ("video_self", "audio_self", "audio_cross", "video_cross")
ARMS = ("ambient", "isolated")
SLOTS = frozenset(range(4 * 48))


def first(tensor, width, n):
    if tensor.ndim != 3 or tensor.size(0) != 1 or tensor.size(1) != n * width:
        raise ValueError("Incompatible anchor bank layout")
    return tensor[:, :width].clone()


def expand(past, current):
    if (
        past.device != current.device
        or current.dtype != past.dtype
        or current.ndim != 3
        or current.shape[0] != 1
        or current.shape[-1] != past.shape[-1]
        or current.shape[1] not in (past.shape[1], 2 * past.shape[1])
    ):
        raise ValueError("Unexpected active inputs")
    return torch.cat((past, current), dim=1)


def history_position(pe, width):
    if pe is None:
        return None
    if len(pe) != 2 or pe[0].shape != pe[1].shape or pe[0].ndim not in (3, 4):
        raise ValueError("Unexpected rotary positions")
    index = pe[0].ndim - 2
    if pe[0].shape[index] != width * 3:
        raise ValueError("Position table lost a group")
    return tuple(x.narrow(index, 0, 2 * width) for x in pe)


@dataclass(frozen=True)
class Contents:
    owner: object
    sigma: object
    prompt: object
    activations: dict
    projected: dict

    def verify(self, backend, name):
        if (
            name != "speaking"
            or self.owner is not backend.reference
            or self.sigma is not backend.sigmas
            or self.prompt is not backend.prompt_contexts[name]
        ):
            raise ValueError("Cannot reuse another call, solver or cue")

    def validate(self):
        if self.activations.keys() != SLOTS or self.projected.keys() != SLOTS:
            raise ValueError("Missing anchor values")
        for index in SLOTS:
            k, v = self.projected[index]
            w = SIZES[index % 4]
            if k.shape != v.shape or not all(
                a.ndim == 3
                and a.shape[:2] == (1, w)
                and a.dtype == torch.bfloat16
                and a.device == k.device
                for a in (k, v, self.activations[index])
            ):
                raise ValueError("Inconsistent anchor tensors")

    def fields(self):
        for index in sorted(SLOTS):
            yield self.activations[index]
            yield from self.projected[index]

    @property
    def size(self):
        return sum(x.numel() * x.element_size() for x in self.fields())

    def stage(self, new):
        """A fixed-address copy lives in the CUDA graph. Never mutate a source."""
        new.validate()
        pairs = list(zip(self.fields(), new.fields(), strict=True))
        if any(
            dst.shape != src.shape or dst.device != src.device or dst.dtype != src.dtype
            for dst, src in pairs
        ):
            raise ValueError("Incompatible staged reference")
        for dst, src in pairs:
            dst.copy_(src)
        return replace(new, activations=self.activations, projected=self.projected)


class Finished(Exception):
    """Unwind the private prefill before drawing any output."""


def portion(args, tokens, *, solo):
    from ltx_core.model.transformer import model

    if (
        args.x.size(1) != 3 * tokens
        or args.ar_current_slice != slice(2 * tokens, 3 * tokens)
        or args.self_attention_mask is not None
    ):
        raise ValueError("Expected two histories and one new group")
    cut = slice(0, tokens) if solo else slice(tokens, 3 * tokens)
    reduced = model._slice_transformer_args(replace(args, ar_current_slice=cut))
    return replace(reduced, ar_current_slice=slice(tokens, reduced.x.size(1)))


def build(b, which):
    """Use silence before any measured PCM. Always rewind generator and history."""
    import fixed as f
    import history

    if (
        which not in ARMS
        or b.warm_profile is not None
        or b.chunk_index != 3
        or b.position != f.FS * f.START
        or np.any(b.audio_left)
        or b.prompt_cache is not None
    ):
        raise ValueError("Construct only from a fresh, three-block quiet history")
    state = f.take(b)
    model = b.modules.transformer.velocity_model
    process = getattr(model, history.PROCESS)
    no_neighbors = which == "isolated"
    raw, kv = {}, {}

    def save(fn, n, index):
        if n != SIZES[index % 4]:
            raise ValueError("Unexpected reference extent")

        def use(q, k, v, heads, mask=None):
            if index in kv or mask is not None:
                raise ValueError("Invalid capture")
            kv[index] = tuple(first(a, n, 1 if no_neighbors else 3) for a in (k, v))
            return fn(q, k, v, heads, mask)

        return use

    def prime(video, audio, perturbations, ar_feature_cache):
        if no_neighbors:
            video = portion(video, 768, solo=True)
            audio = portion(audio, 32, solo=True)
        process(
            video=video,
            audio=audio,
            perturbations=perturbations,
            ar_feature_cache=ar_feature_cache,
        )
        if not ar_feature_cache.populated:
            raise ValueError("No anchor history")
        for i, block in enumerate(ar_feature_cache.block_caches):
            for j, path in enumerate(ACTIONS):
                x = getattr(block, path + "_history")
                raw[4 * i + j] = first(x, SIZES[j], 1 if no_neighbors else 2)
        raise Finished()

    try:
        pcm = np.zeros((f.START + 39) * f.FS, dtype=np.int16)
        b.warm_profile = "speaking"
        with history.install(model, save), patch.object(model, history.PROCESS, prime):
            f.gen(b, f.audio(b, pcm))
    except Finished:
        pass
    finally:
        b.warm_profile = None
        f.put(b, state)
    result = Contents(b.reference, b.sigmas, b.prompt_contexts["speaking"], raw, kv)
    result.validate()
    return result


def finish_groups(cache, bank, video, audio):
    """Restore the full-width history expected by the stock remaining calls."""
    args = (video, audio, audio, video)
    pe = [
        history_position(
            getattr(
                a, "positional_embeddings" if i < 2 else "cross_positional_embeddings"
            ),
            SIZES[i],
        )
        for i, a in enumerate(args)
    ]
    if not cache.populated or len(cache.block_caches) != 48:
        raise ValueError("Expected all 48 layers")
    for i, block in enumerate(cache.block_caches):
        for j, name in enumerate(ACTIONS):
            field = name + "_history"
            r = getattr(block, field)
            if r.size(1) != SIZES[j]:
                raise ValueError("Recent group changed shape")
            setattr(block, field, expand(bank.activations[4 * i + j], r))
            setattr(block, field + "_pe", pe[j])


def restore_geometry(args, out):
    # The post-process overwrites x for both history groups. Use the original
    # input as a placeholder in the skipped group. No history output escapes.
    w = args.x.size(1) // 3
    if out.x.size(1) != 2 * w:
        raise ValueError("Wrong number of dynamic groups")
    return replace(args, x=expand(args.x[:, :w], out.x))


class FixedFirst:
    """Mixin for GraphEngine. Only the first solver step sees full query rows."""

    def stage(self, b, source):
        source.verify(b, "speaking")
        source.validate()
        if (
            self.group_rows
            or self.affine
            or self.projected
            or self.reuse_history
            or self.cue_cache
        ):
            raise ValueError("Test in isolation from other projection changes")
        self.valid = False
        if hasattr(self, "reference_slot"):
            self.reference_slot = self.reference_slot.stage(source)
        else:
            self.reference_slot = replace(
                source,
                activations={k: x.clone() for k, x in source.activations.items()},
                projected={
                    k: tuple(x.clone() for x in pair)
                    for k, pair in source.projected.items()
                },
            )
        self.short = False
        self.valid = True

    def select(self, b, profile):
        if not self.valid:
            raise ValueError("Uninitialized reference bank")
        self.reference_slot.verify(b, b.warm_profile or profile)
        return super().select(b, profile)

    def prepare(self, cache, key, left, q, k, v):
        if not self.short:
            return super().prepare(cache, key, left, q, k, v)
        step, index = key
        if step != 0 or left != 2 * SIZES[index % 4] or k.shape[1] != left:
            raise ValueError("Incompatible reference cache read")
        refk, refv = self.reference_slot.projected[index]
        return q, expand(refk, k), expand(refv, v)

    def compute(self, step, run, video, audio, cache, prefix, result):
        if step or prefix is not None:
            return super().compute(step, run, video, audio, cache, prefix, result)
        if self.short or cache.populated:
            raise ValueError("Reference is already active")
        self.short = True
        try:
            v, a = run(
                portion(video, 768, solo=False),
                portion(audio, 32, solo=False),
                cache,
                prefix,
                result,
            )
            finish_groups(cache, self.reference_slot, video, audio)
            return restore_geometry(video, v), restore_geometry(audio, a)
        finally:
            self.short = False
