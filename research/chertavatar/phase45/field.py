"""Spatial controls from the input still, without generated-frame feedback."""

import numpy as np

EYE = ("plain", "eyes", "eyesoft", "eyeearly", "eyelate", "offeye", "look")
POSTURE = ("plain", "upper", "offupper", "beat", "swapbeat", "bodywide", "bodylate")
# Keep the instruction specific to posture. Audio text continues to use the
# normal profile. Only the visual cross attention at selected queries changes.
ACTIVE = (
    "A conversational upper-body webcam shot with the same person, framing and lighting. "
    "The speaker has a comfortable posture, subtly shifting their shoulders and "
    "leaning forward and settling back with the rhythm of their words. Their torso "
    "moves with their head. Natural blinks and eye contact. The camera is stationary."
)


def fields(eye, mouth):
    x, y, width = eye
    _, chin, _ = mouth
    if not (0 < x < 512 and 0 < y < chin < 384 and 10 <= width < 280):
        raise ValueError("Portrait needs a visible eye span and upper body")
    row, col = np.indices((12, 16)) * 32 + 16
    dx = abs(col - x) / width
    dy = (row - y) / width
    # Resolve both eyes on a coarse token lattice, at least one cell high.
    dist = ((abs(col - x) - 0.32 * width) / max(0.23 * width, 17)) ** 2 + (
        (row - y) / max(0.14 * width, 13)
    ) ** 2
    eyes = np.exp(-0.5 * (dist - dist.min()))
    eyes[(dist > dist.min() + 6) | (row >= chin)] = 0
    # Paired equal-mass control, moved to the sides of the portrait.
    off = np.roll(eyes, 8, axis=1)
    # Protect the face. Preserve a soft interior collar response and avoid
    # acting across the full width of the background.
    band = np.exp(-0.5 * ((dx - 0.93) / 0.51) ** 2)
    upper = (row > chin) * np.clip((dy - 0.72) / 0.55, 0, 1) * band
    if eyes.max() < 0.9 or upper.max() < 0.2:
        raise ValueError("Static regions are outside the image")
    return {
        k: v.astype(np.float32)
        for k, v in {
            "eyes": eyes,
            "offeye": off,
            "look": np.ones_like(eyes),
            "upper": upper,
            "offupper": np.roll(upper, 6, axis=0),
            "bodywide": np.clip((dy - 0.45) / 0.45, 0, 1) * np.clip(1.8 - dx, 0.0, 1),
        }.items()
    }


def action(policy, kind, packet, profile, steps):
    if steps not in (2, 4) or packet.shape != (23, 1920) or packet.dtype != np.int16:
        raise ValueError("Expected a complete 16+7 audio packet")
    if policy not in {"eyes": EYE, "posture": POSTURE}[kind]:
        raise ValueError("Unknown conditioning rule")
    w = np.ones((steps, 2), dtype=np.float32)
    if policy == "plain":
        return "eyes", w * 0
    if kind == "eyes":
        # Only vary the listening view. Speech and onset retain the
        # original cue even if they contain an interval of silence.
        if profile != "quiet":
            w.fill(0)
        if policy == "eyesoft":
            w *= 0.5
        if policy == "eyeearly":
            w[steps // 2 :] = 0
        if policy == "eyelate":
            w[: steps // 2] = 0
        return policy if policy in ("offeye", "look") else "eyes", w
    if profile == "quiet":
        w.fill(0)
    if policy in ("beat", "swapbeat"):
        # Quantize actual energy over each available eight-tick interval.
        # The control swaps the two weights within the very same packet.
        rms = np.sqrt(np.mean(packet[:16].reshape(2, -1).astype("f") ** 2, axis=1))
        level = 20 * np.log10(np.maximum(rms, 1) / 32768)
        q = np.round(np.clip((level + 46) / 22, 0, 1) * 4) / 4
        w *= q[::-1] if policy == "swapbeat" else q
    if policy == "bodylate":
        w[: steps // 2] = 0
    return policy if policy in ("offupper", "bodywide") else "upper", w
