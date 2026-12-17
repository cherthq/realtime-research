"""Bounded change to the video text VALUES during digital silence only.

The attention keys and audio values are retained. The same directional
edit is built once for each solver step and reused in several layer masks.
This is an ablation on an immutable bank, not another denoiser pass.
"""

AREAS = {
    "calmAll": (0, 48),
    "calmEarly": (0, 16),
    "calmMid": (16, 32),
    "calmLate": (32, 48),
}
STRENGTH = 0.5
RELATIVE_CAP = 0.25


def quiet_value(quiet, spoken):
    if (
        quiet.device != spoken.device
        or quiet.shape != spoken.shape
        or quiet.dtype != spoken.dtype
        or quiet.ndim != 3
        or quiet.size(0) != 1
        or not quiet.is_floating_point()
    ):
        raise ValueError("Different or invalid text projections")
    q = quiet.float()
    correction = STRENGTH * (q - spoken.float())
    limit = RELATIVE_CAP * q.norm(dim=-1, keepdim=True)
    ratio = limit / correction.norm(dim=-1, keepdim=True).clamp_min(1.0e-12)
    return (q + correction * ratio.clamp_max(1.0)).to(quiet.dtype)


def build(slots):
    if len(slots.active) != 48 * 4 * 2:
        raise ValueError(
            "Expected two modalities, K and V, and two solver steps per block"
        )
    if set(slots.source) != {"quiet", "speaking", "onset"}:
        raise ValueError("Require the original three immutable profiles")
    staged = {name: list(slots.source["quiet"]) for name in AREAS}
    added = 0
    masks = dict.fromkeys(AREAS, 0)
    # FixedPromptCache enumerates (video K,video V,audio K,audio V).
    # CueSlots iterates two solver steps within each projection.
    for layer in range(48):
        for step in range(2):
            offset = 8 * layer + 2 + step
            value = quiet_value(
                slots.source["quiet"][offset], slots.source["speaking"][offset]
            )
            added += value.numel() * value.element_size()
            for name, (lo, hi) in AREAS.items():
                if lo <= layer < hi:
                    staged[name][offset] = value
                    masks[name] += 1
    slots.source.update(staged)
    return {
        "bytes": added,
        "changed": masks,
        "strength": STRENGTH,
        "bound": RELATIVE_CAP,
    }
