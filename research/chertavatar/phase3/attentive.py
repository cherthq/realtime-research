"""Switch only a range of video text K/Vs after several silent windows.

Alternative conditioned rows are computed once with the original encoder.
The two solver stages keep their own rows. This code never mixes token
indices across differently worded prompts or uses a future input label.
"""

from unittest.mock import patch

BANDS = {
    "attendAll": (0, 48),
    "attendFirst": (0, 16),
    "attendMiddle": (16, 32),
    "attendLast": (32, 48),
}

# Change an equal number of text projections by depth or by solver step.
# Slots are ordered K0, K1, V0, V1, then the four audio projections.
STAGES = {
    "attendMiddle": (16, 32),
    "midLower": (16, 24),
    "midUpper": (24, 32),
    "midEarly": (16, 32),
    "midLate": (16, 32),
}
STEP = {"midEarly": 0, "midLate": 1}
VISUAL = BANDS.keys() | STAGES.keys()

LISTENER = (
    "A single continuous upper-body video call. The person is quietly listening "
    "and looking attentively towards the webcam, with their face toward the viewer. "
    "Their lips rest softly together. They blink naturally, with small relaxed "
    "head and shoulder movements. Stable identity, clothing, body scale, lighting "
    "and background throughout the call."
)


def bearing(left, right, tip):
    """Position of the nose in the face's own coordinate system, not eye contact."""
    import numpy as np

    a, b, c = (np.asarray(point, dtype=float) for point in (left, right, tip))
    x, y = b - a
    size = x * x + y * y
    if size < 8**2:
        return None
    return np.array([[x, y], [-y, x]]) @ (c - (a + b) / 2) / size


def routes(quiet, visual, bands=BANDS):
    if len(quiet) != 48 * 8 or len(visual) != 48 * 4:
        raise ValueError(
            "Expected two video projections and two steps in all 48 layers"
        )
    result = {}
    for name, (start, end) in bands.items():
        rows = list(quiet)
        for i in range(start, end):
            for slot in range(4):
                if name not in STEP or slot % 2 == STEP[name]:
                    rows[8 * i + slot] = visual[4 * i + slot]
        result[name] = rows
    return result


def prepare():
    """Encode the comparison at startup before the text modules leave the GPU."""
    import fixed as f
    import torch
    from realtime.gpu.avatarforever import A2VidDistilledPipeline
    from realtime.listening import QUIET_PROMPT

    encode = A2VidDistilledPipeline._encode_prompt_context
    bank = []

    def extra(model, *, prompt, **kwargs):
        base = encode(model, prompt=prompt, **kwargs)
        if prompt == QUIET_PROMPT:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                condition, _ = encode(model, prompt=LISTENER, **kwargs)
            if condition.shape != base[0].shape or torch.equal(condition, base[0]):
                raise ValueError("Expected a distinct visual cue on the same grid")
            bank.append((condition, base[1]))
        return base

    with patch.object(A2VidDistilledPipeline, "_encode_prompt_context", extra):
        backend = f.start()
    (condition,) = bank
    return backend, condition


def stage(b, engine, context, bands=BANDS):
    """Use a temporary, ungraphed forward pass to capture exact text projections."""
    import fixed as f
    import numpy as np
    import torch

    from .engine import Renderer
    from .graphs import GraphEngine

    if not engine.normalized_text or engine.swap or not engine.cue_cache:
        raise ValueError("Need immutable normalized cue slots")
    original = f.take(b)
    quiet = engine.slots.source["quiet"]
    helper = GraphEngine(freeze_text=True, normalized_text=True)
    helper.model = engine.model
    try:
        with patch.dict(b.prompt_contexts, speaking=context), helper.capture_text(b):
            r = Renderer(b)
            r.render(np.zeros(23 * f.FS, np.int16), 1, "speaking")
            helper.text.freeze()
    finally:
        f.put(b, original)
    source = [
        p.outputs["speaking", step] for p in helper.text.projections for step in (0, 1)
    ]
    visual = []
    for offset, (old, new) in enumerate(zip(quiet, source, strict=True)):
        if old.shape != new.shape or old.dtype != new.dtype or old.device != new.device:
            raise ValueError("Incompatible projection")
        if offset % 8 < 4:
            visual.append(new)
        elif not torch.equal(old, new):
            raise ValueError("Audio text projections must remain unchanged")
    if not any(
        not torch.equal(a, b) for a, b in zip(quiet[:4], visual[:4], strict=True)
    ):
        raise ValueError("No alternate video keys or values")
    staged = routes(quiet, visual, bands)
    kept = {
        id(p): p
        for bank in staged.values()
        for p, v in zip(bank, quiet, strict=True)
        if p is not v
    }
    engine.slots.source.update(staged)
    return {
        "video_bytes": sum(v.numel() * v.element_size() for v in kept.values()),
        "rows": {
            k: sum(x is not y for x, y in zip(v, quiet, strict=True))
            for k, v in staged.items()
        },
        "audio_equal": len(source) - len(visual),
    }
