"""Test the existing exact text-projection cache with the pinned two-step adapter."""

from contextlib import contextmanager
from unittest.mock import patch

import fixed as f
import numpy as np
from realtime.gpu.prompt_cache import FixedPromptCache


@contextmanager
def fixed_text(b):
    """One warmed sampler, one static profile. Always restore the original modules."""
    if b.prompt_cache is not None or len(b.sigmas) != 3 or b.warm_profile is not None:
        raise ValueError("Expected the unmodified two-step sampler")
    layers = b.modules.transformer.velocity_model.transformer_blocks
    original = [
        (obj, name, getattr(obj, name))
        for layer in layers
        for obj in (layer.attn2, layer.audio_attn2)
        for name in ("to_k", "to_v")
    ]
    saved = f.take(b)
    try:
        cache = FixedPromptCache(layers, 2, ("speaking",))
        b.prompt_cache = cache
        with patch.object(b, "warm_profile", "speaking"):
            b.reset()
            pcm = np.zeros((f.START + 7) * f.FS, dtype="<i2")
            for _ in range(3):
                f.gen(b, f.audio(b, pcm))
        cache.freeze()
        f.put(b, saved)
        yield cache
    finally:
        for obj, name, fn in original:
            setattr(obj, name, fn)
        b.prompt_cache = None
        f.put(b, saved)
