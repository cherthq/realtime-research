"""Split a two-step block while keeping the first 16 ticks immutable.

For strict history we precompute the previous tokens without current inputs.
For temporary history we allow a local working copy only through this join.
Attention hooks are scoped to this single offline renderer.
"""

import time
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

import fixed as f
import numpy as np
import realtime.gpu.avatarforever as worker
import torch
from fixed import CANCEL, FS, put, upstream

MAP = {
    "vv": ("attn1", 768),
    "aa": ("audio_attn1", 32),
    "va": ("audio_to_video_attn", 32),
    "av": ("video_to_audio_attn", 768),
}
PROCESS = "_process_transformer_blocks_with_ar_feature_cache"


def history_only(args, n):
    # Keep the original relative positions and time conditioning exactly.
    assert args.x.shape[1] == 3 * n
    assert args.ar_current_slice.start == 2 * n
    assert args.self_attention_mask is None
    past = upstream._slice_transformer_args(
        replace(args, ar_current_slice=slice(0, 2 * n))
    )
    assert past.x.shape[1] == 2 * n
    return replace(past, ar_current_slice=slice(2 * n, 2 * n))


class Prepared(Exception):
    pass


def precompute(b, h, pcm, profile):
    """Compute only previous tokens before a query. Rewind RNG unconditionally."""
    assert b.warm_profile is None and h[1] >= 2
    assert profile in b.prompt_contexts
    torch.cuda.synchronize()
    t = time.perf_counter()
    put(b, h)
    net = b.modules.transformer.velocity_model
    process = getattr(net, PROCESS)
    cache = worker.ARFeatureCache()

    def fill(video, audio, perturbations, ar_feature_cache):
        assert cache is ar_feature_cache and not cache.populated
        process(
            video=history_only(video, 768),
            audio=history_only(audio, 32),
            perturbations=perturbations,
            ar_feature_cache=cache,
        )
        assert cache.populated
        raise Prepared()

    b.warm_profile = profile
    try:
        with (
            patch.object(worker, "ARFeatureCache", lambda: cache),
            patch.object(net, PROCESS, fill),
        ):
            b.generate(pcm, CANCEL)
    except Prepared:
        assert len(cache.block_caches) == len(net.transformer_blocks)
    else:
        raise AssertionError("history prefill did not intercept the first evaluation")
    finally:
        b.warm_profile = None
        put(b, h)
    torch.cuda.synchronize()
    sec = time.perf_counter() - t
    return cache, sec


@contextmanager
def prefix_cache(model, kv):
    # Save current-prefix K/V separately per layer, attention path and step.
    original = getattr(model, PROCESS)
    count = 0

    def process(*args, **kwargs):
        nonlocal count
        count += 1
        return original(*args, **kwargs)

    def capture(fn, n, index):
        def use(q, k, v, heads, mask=None):
            assert k.shape[1] == 3 * n
            key = (count - 1, index)
            assert key not in kv
            kv[key] = tuple(x[:, 2 * n : 2 * n + n // 2].clone() for x in (k, v))
            return fn(q, k, v, heads, mask)

        return use

    with install(model, capture), patch.object(model, PROCESS, process):
        yield
    assert count == 2 and len(kv) == 384


@contextmanager
def install(model, wrap):
    originals = []
    try:
        for layer in model.transformer_blocks:
            for name, n in MAP.values():
                obj = getattr(layer, name)
                fn = obj.attention_function
                obj.attention_function = wrap(fn, n, len(originals))
                originals.append((obj, fn))
        yield
    finally:
        for obj, fn in originals:
            obj.attention_function = fn


def prefix(b, h, short, kv, left, profile, cache):
    put(b, h)
    cue = replace(b.listening.preview(short), profile=profile)
    with (
        prefix_cache(b.modules.transformer.velocity_model, kv),
        patch.object(b.listening, "preview", lambda _, cue=cue: cue),
        patch.object(worker, "ARFeatureCache", lambda: cache),
    ):
        y = f.gen(b, short)
    left.extend([x[:, :, :n].clone() for x, n in zip(b.previous, [2, 16])])
    put(b, h)
    return y.frames[:16].copy()


@contextmanager
def half(b, kv):
    side = 1
    net = b.modules.transformer.velocity_model
    run = getattr(net, PROCESS)
    calls = []

    def select(args, n):
        start = 2 * n + side * n // 2
        assert args.ar_current_slice.start == 2 * n
        return replace(args, ar_current_slice=slice(start, start + n // 2))

    def scatter(x, n):
        y = torch.zeros_like(x.x).repeat(1, 2, 1)
        t = torch.zeros_like(x.embedded_timestep).repeat(1, 2, 1)
        s = slice(side * n // 2, (side + 1) * n // 2)
        y[:, s] = x.x
        t[:, s] = x.embedded_timestep
        return replace(x, x=y, embedded_timestep=t)

    def process(video, audio, perturbations, ar_feature_cache):
        assert ar_feature_cache.populated
        calls.append(len(calls))
        v, a = run(
            video=select(video, 768),
            audio=select(audio, 32),
            perturbations=perturbations,
            ar_feature_cache=ar_feature_cache,
        )
        return scatter(v, 768), scatter(a, 32)

    def capture(fn, n, index):
        def use(q, k, v, heads, mask=None):
            key = (calls[-1], index)
            assert mask is None and k.size(1) == n * 2 + n // 2
            ka, va = kv.pop(key)
            k = torch.cat([k[:, : 2 * n], ka, k[:, 2 * n :]], 1)
            v = torch.cat([v[:, : 2 * n], va, v[:, 2 * n :]], 1)
            return fn(q, k, v, heads, mask)

        return use

    with install(net, capture), patch.object(net, PROCESS, process):
        yield
    assert len(calls) == 2


def suffix(b, h, inp, history, kv, first, profile):
    # Instrumentation is absent from production. Keep the uncommitted half
    # out of decoding and the second media packet.
    olddecode = worker.decode_video

    def dec(z, *args, **kw):
        z = z.clone()
        z[:, :, 4:6].copy_(first[0])
        yield from olddecode(z, *args, **kw)

    original = b.listening.preview
    f.put(b, h)
    cue = replace(original(inp), profile=profile)
    with (
        half(b, kv),
        patch.object(b.listening, "preview", lambda a: cue),
        patch.object(worker, "decode_video", dec),
        patch.object(worker, "ARFeatureCache", lambda: history),
    ):
        y = f.gen(b, inp)
    # The VAE outputs 41 or 57 frames including left context. Only the last 16 belong here.
    assert not kv
    for z, r in zip(b.previous, first):
        z[:, :, : r.shape[2]].copy_(r)
    return y.frames[-16:].copy()


def render(b, h, x, t, profile, strict=False):
    limited = replace(f.feed(x[t * FS : (t + 23) * FS], t, 16), valid_samples=32 * FS)
    if strict:
        blank = f.feed(np.zeros(39 * FS, dtype="<i2"), t, 32)
        cache, _ = precompute(b, h, blank, profile)
    else:
        cache = worker.ARFeatureCache()
    kv = {}
    left = []
    front = prefix(b, h, limited, kv, left, profile, cache)
    torch.cuda.synchronize()
    assert (
        b.position == h[0]
        and torch.equal(b.generator.get_state(), h[2])
        and f.exact(h[5], b.previous)
    )
    back = suffix(
        b, h, f.feed(x[t * FS : (t + 39) * FS], t, 32), cache, kv, left, profile
    )
    torch.cuda.synchronize()
    return np.concatenate([front, back])
