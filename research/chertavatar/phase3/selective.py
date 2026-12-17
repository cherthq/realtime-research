"""Keep shape-sensitive sampler layers on the original GEMM.

Post-RoPE self K/V for *other* video blocks come from the unshortened
front call. Cross-modal projections, if enabled, have one slot per sigma.
Audio keys are already short. They stay on the normal path.
"""

import torch

# Mapping in replay/history.py, checked at Engine construction.
VV, AV = 0, 3


def hooked(module):
    """Adapters in the pinned replay are registered on the projection."""
    return any(
        layer._forward_hooks or layer._forward_pre_hooks for layer in module.modules()
    )


class HistoryReuse:
    def __init__(self, model, mode, *, steps=2, bare=False):
        if steps not in (2, 4) or (steps == 4 and mode == "mixed"):
            raise ValueError("Unsupported history schedule")
        self.steps = steps
        if mode not in ("plain", "mixed", "single"):
            raise ValueError("Unknown selective projection mode")
        self.mode = mode
        self.slots = set()
        blocks = model.transformer_blocks
        skip = []
        for i, block in enumerate(blocks):
            if hooked(block.attn1.to_k) or hooked(block.attn1.to_v):
                skip.append(i)
            else:
                self.slots.add((0, 4 * i + VV))
            if mode == "mixed":
                route = block.video_to_audio_attn
                if not (hooked(route.to_k) or hooked(route.to_v)):
                    self.slots.update((step, 4 * i + AV) for step in range(2))
        expected = [0, 24, 47] if steps == 2 else []
        if bare and (steps != 2 or mode != "single"):
            raise ValueError("Bare control requires the two-step single bank")
        if len(blocks) != 48 or skip != ([] if bare else expected):
            raise ValueError("The sampler's value projection hooks changed")
        if bare:
            # Keep exactly the bank shape and computation of the adapted arm,
            # even though no adapter hooks are present on these three layers.
            self.slots.difference_update((0, 4 * i + VV) for i in expected)

    def attend(self, cache, key, left, q, k, v):
        step, index = key
        slot = (0 if index % 4 == VV else step, index)
        if slot not in self.slots or not hasattr(cache, "video_bank"):
            return q, k, v
        saved = cache.video_bank
        if slot not in saved:
            if step != slot[0] or k.shape[1] <= left or k.shape != v.shape:
                raise ValueError("Missing full-width video history")
            saved[slot] = (k[:, :left].clone(), v[:, :left].clone())
        else:
            kh, vh = saved[slot]
            if k.shape[1] >= left or kh.shape[1] != left or k.shape != v.shape:
                raise ValueError("Unexpected active window extent")
            k = torch.cat((kh, k), dim=1)
            v = torch.cat((vh, v), dim=1)
        return q, k, v

    def splice(self, cache, key, left, width, k, v, prefix):
        """One allocation per projection. Never join and then split history.

        This path only covers saved post-rotary video keys and values. All
        other paths, including eager startup before the bank exists, return
        to the ordinary projection logic.
        """
        step, index = key
        slot = (0, index)
        if slot not in self.slots or not hasattr(cache, "video_bank"):
            return None
        if self.mode != "single" or index % 4 != VV or step not in range(self.steps):
            raise ValueError("Only step-invariant self history can use this path")
        if slot not in cache.video_bank:
            raise ValueError("Missing committed history")
        kh, vh = cache.video_bank[slot]
        ka, va = prefix
        if (
            kh.shape[1] != left
            or k.shape[1] != width
            or ka.shape[1] < width
            or ka.shape[1] % width
            or k.shape != v.shape
            or kh.shape != vh.shape
            or ka.shape != va.shape
            or not (k.dtype == ka.dtype == kh.dtype == v.dtype == va.dtype == vh.dtype)
        ):
            raise ValueError("Mismatched checkpoint projections")
        return torch.cat((kh, ka, k), 1), torch.cat((vh, va, v), 1)

    def finish(self, cache, step):
        if not hasattr(cache, "video_bank"):
            return
        if set(cache.video_bank) != {s for s in self.slots if s[0] <= step}:
            raise ValueError("Incomplete selective projection bank")
        # Raw cross features must live through both front calls.
        path, name = (VV, "video_self") if step == 0 else (AV, "video_cross")
        for i, block in enumerate(cache.block_caches):
            if (step, i * 4 + path) in self.slots:
                setattr(block, name + "_history", None)
                setattr(block, name + "_history_pe", None)
