"""Causal modulation of motion already present in the decoder.

The filter reads a stream of normalized features. There is one prior overlap
sample, 16 new samples and possibly one uncommitted right neighbor. The latter
can affect only its own filter output. Keep the display state local to this
linear replay, separate from the immutable model and decoder checkpoints.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np

GAIN = 0.30
BOUND = 0.15
DECAY = 15 / 16
METHODS = ("joint", "bandBody", "bandAbove", "bandDamp", "bandRaw")


def matrix(n, raw=False):
    """Express a causal recurrence as one small dense matrix per window.

    Columns are the incoming slow average, two previous samples and n new
    samples. Output row zero advances the average only through sample 16.
    Remaining rows are the band signal for each new sample.
    """
    if n not in (16, 17):
        raise ValueError("Expected a half and optional provisional sample")
    basis = np.eye(3 + n)
    average = basis[0]
    band = []
    for j in range(3, 3 + n):
        low = basis[j] if raw else (basis[j] + 2 * basis[j - 1] + basis[j - 2]) * 0.25
        average = DECAY * average + (1 - DECAY) * low
        band.append(low - average)
        if j == 18:
            boundary = average
    return np.stack([boundary, *band]).astype(np.float32)


@dataclass(frozen=True)
class State:
    prefix: object
    previous: object


def process(x, state, weight, coeff, gain):
    """Apply one half, returning an owned boundary. No in-place history writes."""
    import torch

    if x.ndim != 5 or x.shape[0] != 1 or x.size(2) not in (17, 18):
        raise ValueError("Unexpected normalized feature layout")
    _, channels, ticks, h, w = x.shape
    if weight.shape != (h, w) or coeff.shape != (ticks, ticks + 2):
        raise ValueError("Region or temporal basis mismatch")
    with torch.autocast(device_type=x.device.type, enabled=False):
        if state is None:
            prefix = x[:, :, :1].expand(-1, -1, 3, -1, -1).float()
            initial = x[:, :, :1]
        else:
            prefix = state.prefix
            initial = x[:, :, :1] + state.previous
        inputs = torch.cat([prefix, x[:, :, 1:].float()], 2)
        result = (coeff @ inputs.flatten(3)).reshape(1, channels, ticks, h, w)
        band = result[:, :, 1:]
        # Cancel a spatially constant illumination signal in each channel.
        band = band - band.mean(dim=(-2, -1), keepdim=True)
        change = (band * gain).clamp_(-BOUND, BOUND).mul_(weight).to(x.dtype)
        y = torch.cat([initial, x[:, :, 1:] + change], 2)
        memory = torch.cat([result[:, :, :1], inputs[:, :, 17:19]], 2)
        return y, State(memory, change[:, :, 15:16].clone())


def coefficients(device, raw):
    import torch

    return {n: torch.as_tensor(matrix(n, raw), device=device) for n in (16, 17)}


class Filter:
    def __init__(self, original, arm, weights, basis, counts):
        self.original = original
        self.arm = arm
        self.weights = weights
        self.basis = basis
        self.state = None
        self.counts = counts

    def __call__(self, module, inputs, features):
        import torch
        import torch.nn.functional as F

        x = self.original(module, inputs, features)
        # On an all-silent first request the renderer decodes a full
        # speculative block, then returns only its first half. The last
        # convolution needs just one position to the right of that half.
        n = x.shape[2] - 1
        if n not in (16, 17, 32):
            raise ValueError("Unexpected decoder extent")
        self.counts[self.arm, n] += 1
        if self.arm == "joint":
            return x
        if self.weights.ndim == 4:
            self.weights = F.interpolate(
                self.weights, size=x.shape[-2:], mode="bilinear", align_corners=False
            )[0, 0]
        gain = -GAIN if self.arm == "bandDamp" else GAIN
        width = min(n, 17)
        y, self.state = process(
            x[:, :, : width + 1], self.state, self.weights, self.basis[width], gain
        )
        return torch.cat([y, x[:, :, 18:]], 2) if n == 32 else y


class BandTrial:
    natural = True
    methods = METHODS

    def __init__(self):
        self.counts = Counter()
        self.maps = {}

    def observe(self, b):
        pass

    def load(self, data, who):
        import torch

        from phase3.lip_attention import location

        from .harmonic import mask

        person = who.rsplit("-", 1)[1]
        if person not in self.maps:
            w = torch.as_tensor(mask(location(person))[..., 0], device=self.b.device)[
                None, None
            ]
            self.maps[person] = (w, w.flip(-2))
        self.weights = self.maps[person]
        return {"support": float(self.weights[0].sum()), "gain": GAIN, "bound": BOUND}

    def prime(self, b, args):
        from phase3.graphs import streaming

        self.basis = [coefficients(b.device, raw) for raw in (False, True)]
        self.engine = streaming(args)
        self.engine.prime(b)

    def stage(self, arm):
        return self.engine

    def configure(self, runner, arm):
        if runner.appearance is None or runner.step != 16 or arm not in self.methods:
            raise ValueError("Expected an anchored half renderer")
        runner.appearance = Filter(
            runner.appearance,
            arm,
            self.weights[arm == "bandAbove"],
            self.basis[arm == "bandRaw"],
            self.counts,
        )

    def verify(self):
        trace = {m: [self.counts[m, n] for n in (17, 16, 32)] for m in self.methods}
        if len({tuple(v) for v in trace.values()}) != 1 or any(
            a + b != 161 or c != 161 or b == 0 for a, c, b in trace.values()
        ):
            raise ValueError("Incomplete decoder comparison")
        return trace


def calibration():
    """Known horizontal translations in one channel, sampled at 25 Hz."""
    import torch

    width = 49
    weight = torch.ones(1, width)
    coeff = coefficients("cpu", False)
    rows = []
    for frequency in (0.5, 1.0, 2.0, 12.5):
        ts = np.arange(0, 609)
        oscillator = np.exp(2j * np.pi * ts * frequency / 25)
        shift = 0.40 * oscillator.real
        grid = np.arange(width) - width // 2
        # Smooth bright bar with two edges. Read its signed center of mass.
        x = grid[None, :] - shift[:, None]
        values = 0.5 * (np.tanh((x + 6) / 2) - np.tanh((x - 6) / 2))
        feature = torch.from_numpy(values.astype("f"))[None, None, :, None, :]
        result = []
        state = None
        for first in range(0, 608, 16):
            window = feature[:, :, first : first + 17]
            y, state = process(window, state, weight, coeff[16], GAIN)
            result.append(y[0, 0, 1:, 0].numpy())
        a = np.vstack(result)[-400:]
        observed = (a @ grid) / a.sum(axis=-1)
        reference = shift[-400:]
        carrier = oscillator[-400:].conj()
        ratio = (carrier @ observed) / (carrier @ reference)
        rows.append(
            (
                frequency,
                abs(ratio),
                1000 * np.angle(ratio) / (2 * np.pi * frequency),
                abs(observed - reference).max(),
            )
        )
    return np.asarray(rows)
