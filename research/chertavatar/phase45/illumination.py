"""Subtract only a portrait-calibrated direction from the final clean estimate."""

from .contraction import FILTERS, Filtered
from .exposure import Guard, RULES, scale
from .photometry import directions
from .trigger import HOLDS, Timed

LIGHT = ("luma", "tint", "luma_if", "tint_if", "turned")
EXTRA = (*LIGHT, *HOLDS, *FILTERS)
ARMS = ("plain", "weak", *LIGHT)


def setup(b, who, names):
    """The optional calibration occurs once before any graph is captured."""
    if set(names).intersection(LIGHT):
        from .photometry import calibrate

        return calibrate(b, who)
    return None


def correct(prediction, source, basis, name):
    """Correct only an excess loss. Leave spatial differences unchanged in FP32."""
    import torch

    if name not in LIGHT:
        raise ValueError("Expected a calibrated intervention")
    x = prediction.float()
    if x.ndim != 3 or x.shape[1:] != (192, 128):
        raise ValueError("Unexpected video coordinates")
    first, radius = source
    delta = x.mean(1, keepdim=True) - first
    D, P = basis
    magnitude = delta @ P
    distance = magnitude.mean(-1, keepdim=True)
    w = ((distance - 0.15) / 0.20).clamp(0, 1)
    w = w.square() * (3 - 2 * w)
    if name.endswith("_if"):
        w = w * (scale(delta) > 0.27 * radius)
    # The wrong-direction control uses a real trigger and the original
    # magnitude. Rolling a coefficient vector changes its norm support, so
    # rotate only the correction itself.
    shift = (magnitude - 0.07).clamp(0, 0.85) @ D
    if name == "turned":
        shift = shift.roll(17, -1)
    y = torch.where(w > 0, x - w * shift, x)
    return y.to(prediction.dtype), distance.flatten(), w.flatten()


class Calibrated(Guard):
    """Reuses the cumulative counters and pre-block bounds of the DC trial."""

    def __init__(self, anchor, name, means):
        if name not in LIGHT or means is None:
            raise ValueError("Need a real calibration")
        super().__init__(anchor, "weak")
        self.name = name
        self.basis = directions(means, not name.startswith("tint"))

    def __call__(self, step, part, x):
        if step != 3:
            return None
        y, level, weight = correct(x, self.source, self.basis, self.name)
        self.values.append((level, weight))
        return y


def construct(anchor, name, means):
    if name in RULES:
        return Guard(anchor, name)
    if name in FILTERS:
        return Filtered(anchor, name)
    if name in HOLDS:
        return Timed(anchor, name)
    return Calibrated(anchor, name, means)
