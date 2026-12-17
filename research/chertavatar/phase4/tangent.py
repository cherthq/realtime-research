"""Carry one difference of *committed* decoder features to a new window."""

import numpy as np


def slope_curve(length=5):
    # Correction at -1 is zero. At 0 equal the entire slope discrepancy.
    # Penalize acceleration, constrain two terminal samples to zero.
    if not 2 <= length <= 7:
        raise ValueError("Correction must die out within eight pictures")
    d = np.diff(np.eye(length + 2), n=2, axis=0)
    middle = np.linalg.lstsq(d[:, 2:-2], -d[:, 1], rcond=None)[0]
    return np.r_[1.0, middle]


def match(previous, penultimate, features, weights):
    """After position correction, remove an initial difference mismatch."""
    if (
        previous.shape != penultimate.shape
        or previous.shape != features[:, :, :1].shape
        or weights.shape[:2] != (1, 1)
        or weights.shape[-2:] not in ((1, 1), features.shape[-2:])
        or not 1 <= weights.size(2) < features.size(2) - 2
    ):
        raise ValueError("Expected one adjacent sample and independent tail")
    target = previous - penultimate
    current = features[:, :, 1:2] - features[:, :, :1]
    features[:, :, 1 : 1 + weights.size(2)].addcmul_(target - current, weights)


def preserve_lips(region, shape, *, up=False, scale=1.0):
    """Full half-slope outside the portrait's mouth, zero in its center.

    Input landmarks are from the original 512 x 384 portrait, not future
    pictures. The static mask is deliberately broad enough for some drift.
    """
    x, y, width = region
    h, w = shape
    if not (
        4 <= width < 256
        and 0 < x < 512
        and 96 <= y < 384
        and h > 0
        and 4 * h == 3 * w
        and 0.5 <= scale <= 1.5
    ):
        raise ValueError("Expected a calibrated portrait and 4:3 features")
    size = max(36, width) * scale
    u = (np.arange(w) + 0.5) * (512 / w) - x
    v = (np.arange(h) + 0.5) * (384 / h) - (y - 96 * int(up))
    radius = np.hypot(v[:, None] / 0.65, u[None, :]) / size
    t = np.clip((radius - 0.65) / 0.5, 0, 1)
    return 0.5 * t * t * (3.0 - 2 * t)


def follow_through(observations):
    """Check for a displaced peak a few pictures after a correction.

    Use scheduled intervals. A missed display tick doubles the denominator
    for velocity, and is included in elapsed midpoint time for acceleration.
    """
    by_tick = []
    previous_t, previous_v, previous_dt = None, None, None
    for t, _, flow in observations:
        if t > 22:
            break
        if previous_t is not None and t >= 6:
            if len(flow) < 3 or not flow[2]:
                raise ValueError("Head motion unavailable")
            dt = t - previous_t
            if dt not in (1, 2):
                raise ValueError("Unknown playback interval")
            velocity = np.asarray(flow[2][:2], dtype=float) / dt
            if t >= 8:
                if previous_v is None:
                    raise ValueError("No velocity before repair")
                accel = (velocity - previous_v) * 2 / (previous_dt + dt)
                by_tick.append((t, np.linalg.norm(velocity), np.linalg.norm(accel)))
            previous_v, previous_dt = velocity, dt
        previous_t = t
    if (
        not by_tick
        or by_tick[0][0] != 8
        or 16 not in {x[0] for x in by_tick}
        or len(by_tick) < 14
    ):
        raise ValueError("Missing boundary measurements")
    out = {}
    for i, name in enumerate(("speed", "accel"), 1):
        for start in (8, 16):
            values = [r[i] for r in by_tick if start <= r[0] <= start + 6]
            out[name + str(start)] = float(max(values))
            out[name + "_next" + str(start)] = float(max(values[1:]))
    return out


# Each recording is paired with two portraits outside the correction design.
HELD = ("call01", "call03", "call04", "call05", "call06", "call08", "call09", "call10")


def sustained_spans(wave, size):
    """Find two non-overlapping cuts, with two audible windows beforehand."""
    x = wave[: len(wave) // size * size].astype(np.float64).reshape(-1, size)
    energy = np.square(x).mean(axis=1)
    # Use signal at both sides of the cut. Never score a generated video
    # to select the cut time.
    candidates = {}
    for t in range(48, len(energy) - 16 + 1):
        strength = min(
            energy[t + a : t + b].mean()
            for a, b in [(-32, -16), (-16, 0), (0, 8), (8, 16), (6, 10)]
        )
        if strength >= 32768**2 * 10 ** (-42 / 10):
            candidates[t] = strength
    pairs = [(i, j) for i in candidates for j in candidates if j >= i + 16]
    if not pairs:
        raise ValueError("Two distinct sustained speech spans required")
    return max(
        pairs,
        key=lambda p: (min(candidates[t] for t in p), sum(candidates[t] for t in p)),
    )


TRAJECTORY = (
    "original",
    "repair",
    "smallSlope",
    "unmasked",
    "upperPath",
    "weakPath",
    "lipPath",
)


def penalty(weight, *, boundary=1.0):
    """Map nine samples at t=-1..7 to the change at t=1..5 only.

    Minimize ||delta||² + weight ||D²(x + P delta)||² where P inserts
    the five free increments. Both velocities at the anchors stay fixed.
    An affine feature path has zero cost at delta=0.
    """
    if not np.isfinite(boundary) or boundary < 0:
        raise ValueError("Invalid first-velocity weight")
    if not np.isfinite(weight) or weight < 0:
        raise ValueError("Nonnegative curvature penalty required")
    d = np.diff(np.eye(9), n=2, axis=0)
    d[0] *= np.sqrt(boundary)
    free = d[:, 2:7]
    return np.linalg.solve(np.eye(5) + weight * free.T @ free, -weight * free.T @ d)


def regularize(previous, penultimate, features, kernel, mask):
    """Apply the precomputed map to features already present in one decode."""
    import torch

    if (
        previous.shape != penultimate.shape
        or previous.shape != features[:, :, :1].shape
        or features.size(2) < 9
        or kernel.shape != (5, 9)
        or mask.shape not in (features.shape[-2:], (1, 1))
    ):
        raise ValueError("Invalid temporal support")
    source = torch.cat((penultimate, previous, features[:, :, 1:8]), dim=2)
    delta = torch.matmul(kernel, source.flatten(3)).unflatten(-1, features.shape[-2:])
    features[:, :, 1:6].addcmul_(delta, mask)


# The confirmation uses new noise on the same recordings and cut points.
CONFIRM = (*TRAJECTORY, "uniformPose", "phasePose")
CONFIRM_JOBS = ("cutnew", "cutmid")
LATE_JOBS = ("cutlate", "cutmid", "cutsteady", "cutbrake")


def strategy(arm, profile):
    """Choose the decoder edit and the one-pixel-wide motion activation band."""
    if arm not in CONFIRM[-2:] or profile not in ("onset", "speaking"):
        raise ValueError("Unsupported repair or inactive speech")
    if arm == "uniformPose":
        return "smallSlope", 1
    return ("lipPath", 1) if profile == "onset" else ("smallSlope", 2)
