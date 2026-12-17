"""One set of immutable text projections across serial ablation graphs.

Only a single GPU owner can switch the active profile. Replaying graphs in
parallel or for independent callers is outside this offline protocol.
"""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch


@contextmanager
def borrow(engine, backend, owner):
    """Reuse an already-checked prompt cache during a second graph capture."""
    if (
        owner is engine
        or owner.model is not engine.model
        or engine.model is not backend.modules.transformer.velocity_model
        or engine.model.training
        or torch.is_grad_enabled()
        or owner.priming
        or not owner.branches
        or not owner.freeze_text
        or not engine.freeze_text
        or any(
            getattr(owner, k) != getattr(engine, k)
            for k in ("normalized_text", "cue_cache", "swap")
        )
        or owner.schedule is not backend.sigmas
        or backend.prompt_cache is not None
        or any(backend.prompt_contexts[n] is not x for n, x in owner.prompts.items())
        or (owner.slots is not None) != owner.cue_cache
        or engine.text is not None
    ):
        raise ValueError(
            "Expected the same frozen model, profile, capture modes and solver"
        )

    cache = owner.text
    targets = [
        (attn, name)
        for block in engine.model.transformer_blocks
        for attn in (block.attn2, block.audio_attn2)
        for name in ("to_k", "to_v")
    ]
    if not targets or len(targets) != len(cache.projections):
        raise ValueError("Different projection layout")
    for (attn, name), p in zip(targets, cache.projections, strict=True):
        if not p.frozen:
            raise ValueError("Owner is still collecting projections")
        source = p.source
        if engine.normalized_text and name == "to_k":
            source, norm = source
            if norm is not attn.k_norm:
                raise ValueError("Changed text normalization")
        if source is not getattr(attn, name):
            raise ValueError("Changed text projection")
    if owner.slots is not None:
        owner.slots.stage("speaking")
    engine.prompts, engine.schedule = owner.prompts, owner.schedule
    engine.slots, engine.text = owner.slots, cache
    engine.borrowed_text = True
    with ExitStack() as stack:
        stack.enter_context(patch.object(backend, "prompt_cache", cache))
        for (attn, name), p in zip(targets, cache.projections, strict=True):
            stack.enter_context(patch.object(attn, name, p))
            if engine.normalized_text and name == "to_k":
                stack.enter_context(patch.object(attn, "k_norm", torch.nn.Identity()))
        yield
