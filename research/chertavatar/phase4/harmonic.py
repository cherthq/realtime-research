"""Temporal contrast in a pair of solver predictions, only at the active half."""

from collections import Counter
from unittest.mock import patch
from weakref import ref

import numpy as np

from .phaseangle import CHANNELS, SHAPE, TOKENS

GAIN = 0.30
# Evaluation, sign, displaced support, translation-only projection.
SCHEDULE = {
    "joint": (-1, 0, False, False),
    "lastPair": (1, 1, False, False),
    "earlyPair": (0, 1, False, False),
    "lastDamp": (1, -1, False, False),
    "lastAbove": (1, 1, True, False),
    "shiftPair": (1, 1, False, True),
    "shiftAbove": (1, 1, True, True),
}


def mask(point):
    x, y, width = point
    if not (0 < x < 512 and 0 < y < 384 and 4 <= width <= 256):
        raise ValueError("Invalid portrait location")
    rows, cols = np.mgrid[: SHAPE[0], : SHAPE[1]]
    dy = 32 * (rows + 0.5) - y
    dx = abs(32 * (cols + 0.5) - x)
    extent = 105 + np.clip(0.4 * dy, 0, 65)
    w = np.clip((extent - dx) / 44, 0, 1) * np.clip((dy - 52) / 48, 0, 1)
    if (w * w[::-1]).any() or w.sum() < 5:
        raise ValueError("Missing disjoint control region")
    return w.astype(np.float32)[..., None]


def axis(mean, delta, w):
    """Weighted least squares on the two spatial derivatives. No host readback."""
    import torch

    y, x = torch.gradient(mean, dim=(0, 1))
    xw, yw = x * w, y * w
    xy = (xw * y).sum()
    xx, yy = (xw * x).sum(), (yw * y).sum()
    ridge = 0.005 * (xx + yy) + 1e-6
    xx, yy = xx + ridge, yy + ridge
    a, b = (xw * delta).sum(), (yw * delta).sum()
    den = (xx * yy - xy.square()).clamp_min(1e-12)
    return x * ((yy * a - xy * b) / den) + y * ((xx * b - xy * a) / den)


def change(prediction, suffix, weight, gain, projected):
    """Leave history, the other pair and all non-video channels unchanged."""
    if (
        prediction.ndim != 3
        or prediction.size(0) != 1
        or prediction.size(1) < 4 * TOKENS
        or prediction.size(1) % TOKENS
        or prediction.size(2) < CHANNELS
        or tuple(weight.shape) != (*SHAPE, 1)
    ):
        raise ValueError("Unexpected video token layout")
    start = prediction.size(1) - (2 if suffix else 4) * TOKENS
    focus = prediction[:, start : start + 2 * TOKENS, :CHANNELS]
    a, b = focus.reshape(2, *SHAPE, CHANNELS).float().unbind(0)
    delta = (b - a) * 0.5
    if projected:
        delta = axis((a + b) * 0.5, delta, weight)
    update = (gain * weight) * delta
    out = prediction.clone()
    out[:, start : start + TOKENS, :CHANNELS].copy_(
        (a - update).reshape(1, TOKENS, CHANNELS)
    )
    out[:, start + TOKENS : start + 2 * TOKENS, :CHANNELS].copy_(
        (b + update).reshape(1, TOKENS, CHANNELS)
    )
    return out


class Harmonics:
    natural = True
    methods = tuple(SCHEDULE)

    def __init__(self):
        self.hits = Counter()
        self.cache = {}

    def observe(self, b):
        from phase3.lip_attention import LipAudio

        LipAudio(b).check_layout(b)

    def load(self, data, who):
        import torch

        from phase3.lip_attention import location

        person = who.rsplit("-", 1)[1]
        if person not in self.cache:
            w = torch.as_tensor(mask(location(person)), device=self.b.device)
            self.cache[person] = (w, w.flip(0))
        self.masks = self.cache[person]
        return {"gain": GAIN, "support": float(self.masks[0].sum())}

    def prime(self, b, args):
        from phase3.graphs import streaming

        self.engine = streaming(args)
        self.engine.prime(b)

    def stage(self, arm):
        return self.engine

    def configure(self, runner, arm):
        from realtime.gpu import avatarforever as worker

        original = worker.EulerDiffusionStep.step
        render = runner.render.__func__
        get_runner = ref(runner)
        edit, sign, above, projected = SCHEDULE[arm]
        w = self.masks[int(above)]

        def run(pcm, *args, **kwargs):
            r = get_runner()
            suffix = bool(len(r.cursor.pcm))
            count = 0

            def substitute(obj, latent, prediction, sigmas, step):
                nonlocal count
                if count != step or count > 1:
                    raise ValueError("Unexpected denoising step")
                if count == edit:
                    prediction = change(prediction, suffix, w, sign * GAIN, projected)
                    self.hits[arm, suffix] += 1
                count += 1
                return original(obj, latent, prediction, sigmas, step)

            with patch.object(worker.EulerDiffusionStep, "step", substitute):
                result = render(r, pcm, *args, **kwargs)
            if count != 2:
                raise ValueError("Expected two predictions")
            return result

        runner.render = run

    def verify(self):
        return {
            m: [self.hits[m, right] for right in (False, True)] for m in self.methods
        }
