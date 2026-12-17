"""Spatial rotary positions in two-step 640 × 480 inference.

The 512 × 384 render supplies only the low-band Gaussian draw. All arms
share the same independent high band. Keep temporal and cross positions
and the decoder's spatial grid fixed.
"""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

from .couple import Paired

SCALES = {
    "matched": (1.0, 1.0),
    "compact": (0.8, 0.8),
    "coarse": (0.8, 1.0),
    "fine": (1.0, 0.8),
}


def spatial(x, scale):
    import torch

    if x.ndim not in (3, 4) or x.shape[1] not in (1, 3) or not x.is_floating_point():
        raise ValueError("Expected video or cross positions")
    if x.shape[1] == 1 or scale == 1.0:
        return x
    if scale != 0.8:
        raise ValueError("Only the registered 640-to-512 position scale")
    return torch.cat((x[:, :1], (x[:, 1:].float() * scale).to(x.dtype)), dim=1)


def band_mix(base, rotated, indices, max_pos):
    """LTX packs time, y and x phases consecutively for each frequency."""
    import math

    import torch

    if (
        base.shape != rotated.shape
        or base.shape[-1] != 3 * indices.numel()
        or len(max_pos) != 3
    ):
        raise ValueError("Expected LTX video rotation triplets")
    dims = base.new_tensor([0, 384, 512], dtype=torch.float32)
    cycles = (
        indices.to(device=base.device, dtype=torch.float32).reshape(-1, 1)
        * dims
        / (math.pi * dims.new_tensor(max_pos))
    )
    amount = ((4 - cycles) / 3).clamp(0, 1)
    amount[:, 0] = 0
    amount = amount.flatten().to(base.dtype)
    return torch.where(amount == 1, rotated, base + (rotated - base) * amount)


@contextmanager
def rescale(preprocessor, arm, log, *, band=False):
    """Select by actual denoising call, including position cache hits."""
    base = preprocessor.prepare
    simple = preprocessor.simple_preprocessor
    original = simple._prepare_positional_embeddings
    step = 0

    def prepare(*args, **kwargs):
        nonlocal step
        log[arm, "steps"] += 1
        result = base(*args, **kwargs)
        step = 1 - step
        return result

    def position(**kw):
        source = kw["positions"]
        written = spatial(source, SCALES[arm][step])
        log[arm, "self" if source.shape[1] == 3 else "cross"] += 1
        if written is not source:
            log[arm, "scaled" + str(step)] += 1
        kw["positions"] = written
        if not band or written is source:
            return original(**kw)
        # Only patch the local self-attention call on the single GPU owner.
        from ltx_core.model.transformer import rope

        generate = rope.generate_freqs
        calls = 0

        def mixed(indices, indices_grid, max_pos, use_middle_indices_grid):
            nonlocal calls
            calls += 1
            base = generate(indices, source, max_pos, use_middle_indices_grid)
            rotated = generate(indices, indices_grid, max_pos, use_middle_indices_grid)
            return band_mix(base, rotated, indices, max_pos)

        with patch.object(rope, "generate_freqs", mixed):
            result = original(**kw)
        if calls != 1:
            raise ValueError("Expected one frequency grid")
        log[arm, "mixed"] += 1
        return result

    with (
        patch.object(preprocessor, "prepare", prepare),
        patch.object(simple, "_prepare_positional_embeddings", position),
    ):
        yield
    if step:
        raise ValueError("Incomplete pair of denoising evaluations")


class Spatial(Paired):
    def __init__(self, *, band=False):
        super().__init__(640)
        self.band = band
        self.methods = tuple(SCALES)
        self.log = Counter()

    def prime(self, b, args):
        from phase3.schedule_cache import Schedule

        super().prime(b, args)
        if not isinstance(self.engine.embedding_cache, Schedule):
            raise TypeError("Need a separate coordinate cache for each arm")
        self.schedules = {arm: Schedule(self.engine.model) for arm in self.methods}

    @contextmanager
    def paired(self, b, d, arm, h, anchor):
        # Warmup in panel.run uses the original engine. Bind a different
        # schedule before any silent prefix or speech can be measured.
        saved = self.engine.embedding_cache
        self.engine.embedding_cache = self.schedules[arm]
        try:
            with (
                rescale(
                    self.engine.model.video_args_preprocessor,
                    arm,
                    self.log,
                    band=self.band,
                ),
                super().paired(b, d, arm, h, anchor) as record,
            ):
                yield record
        finally:
            self.engine.embedding_cache = saved

    def verify(self):
        result = super().verify()
        hits = {}
        for arm, values in SCALES.items():
            if (
                not self.log[arm, "steps"]
                or self.log[arm, "self"] != self.log[arm, "cross"]
                or any(
                    bool(self.log[arm, "scaled" + str(i)]) != (s != 1)
                    for i, s in enumerate(values)
                )
                or self.log[arm, "mixed"]
                != self.band * sum(self.log[arm, "scaled" + str(k)] for k in (0, 1))
                or not self.schedules[arm].hit
            ):
                raise ValueError("Expected changes to spatial positions only")
            hits[arm] = self.schedules[arm].stats()
        result.update(
            scales=SCALES,
            positions={f"{a}/{k}": v for (a, k), v in self.log.items()},
            schedules=hits,
        )
        return result
