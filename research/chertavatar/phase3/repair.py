"""Calibration-only residual heads for the final VAE projection.

The target is the same decoder with four more temporal latents. Calibration
uses either independent Gaussian fields or two overlapping startup decodes.
The fitted matrices never see speech or the held-out replay trajectories.
The final convolution does not feed back into the saved motion state.
"""

import torch

# All factors and strengths are fixed before looking at avatar outputs.
CASES = {
    "cycle": ("cycle", 1.0),
    "deltas": ("deltas", 1.0),
    "dampedDelta": ("deltas", 0.5),
    "stateDelta": ("context", 1.0),
    "lightDelta": ("context", 0.5),
}
ARMS = ("window", "match", *CASES)
COUNT = 12
SEED = 14879
TICKS = 8


def fields(seed=SEED, n=COUNT):
    """Vary temporal correlation and scale with an independent RNG."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    for i in range(n):
        # [1,128,12,6,8] gives 3,072 spatial feature vectors per tick.
        base = torch.randn((1, 128, 1, 6, 8), generator=rng)
        drift = torch.randn((1, 128, 12, 6, 8), generator=rng).cumsum(2)
        drift.div_(torch.arange(1, 13).sqrt().view(1, 1, 12, 1, 1))
        mix = (0.10, 0.26, 0.45, 0.72)[i % 4]
        yield (base * (1.0 - mix**2) ** 0.5 + drift * mix) * (0.45, 0.78, 1.0)[
            i // 4 % 3
        ]


def flatten(x):
    if x.ndim != 5 or x.size(0) != 1 or x.size(2) != TICKS:
        raise ValueError("Expected one group of eight activations")
    return x[0].permute(1, 2, 3, 0).reshape(TICKS, -1, x.size(1))


def predictors(x, mode):
    """Each position reads the current output phase and two earlier phases."""
    if x.size(2) < 2 * TICKS:
        raise ValueError("No previous cycle in this slice")
    now = x[:, :, -TICKS:]
    cycle = now - x[:, :, -2 * TICKS : -TICKS]
    if mode == "cycle":
        return flatten(cycle)
    past = now - x[:, :, -TICKS - 1 : -1]
    if mode == "deltas":
        return flatten(torch.cat((cycle, past), dim=1))
    if mode == "context":
        return flatten(torch.cat((cycle, past, now), dim=1))
    raise ValueError("Unknown predictor")


def solve(gram, cross, ridge=0.08):
    """Regularize each channel relative to its own observed energy."""
    if not 0 < ridge <= 1 or not torch.isfinite(gram).all():
        raise ValueError("Unstable fit")
    scale = gram.diagonal(dim1=1, dim2=2).clamp_min(1e-4)
    normal = gram + torch.diag_embed(ridge * scale)
    w = torch.linalg.solve(normal, cross)
    if not torch.isfinite(w).all():
        raise ValueError("Nonfinite boundary map")
    return w


class Tail:
    """One matrix product across the last eight subpixel frames of a back half."""

    def __init__(self, weights):
        self.weights = weights

    def hook(self, label):
        mode, factor = CASES[label]
        w = self.weights[mode]

        def correct(module, args, output):
            (x,) = args
            _, channels, n, h, width = output.shape
            # The support-trimming hook runs after this hook. The uncut
            # projection includes the one-frame left halo.
            if n not in (17, 33) or x.shape[2] != n or output.size(0) != 1:
                raise ValueError("Apply only to a true right boundary")
            if w.shape != (
                TICKS,
                x.size(1) * {"cycle": 1, "deltas": 2, "context": 3}[mode],
                channels,
            ):
                raise ValueError("Projection layout changed")
            delta = torch.bmm(predictors(x, mode), w)
            delta = delta.view(TICKS, h, width, channels).permute(3, 0, 1, 2)
            # Bound each RGB correction by eight levels on the 0..255 scale.
            change = (delta * factor).clamp_(-16 / 255, 16 / 255)
            output[0, :, -TICKS:].add_(change)
            return output

        return correct


@torch.inference_mode()
def calibrate(decoder, dtype, device):
    """Accumulate only X'X and X'Y. No footage or decoded tensors are retained."""
    modes = ("cycle", "deltas", "context")
    sums = {}
    if decoder.causal or decoder.timestep_conditioning:
        raise ValueError("Need deterministic symmetric decoder")
    rng = torch.Generator(device=device).manual_seed(SEED)

    def snapshot(z):
        pair = []

        def take(module, args, out):
            pair.append((args[0], out))

        with (
            decoder.conv_out.register_forward_hook(take),
            torch.autocast(device_type=torch.device(device).type, dtype=dtype),
        ):
            decoder(z, generator=rng)
        (result,) = pair
        return result

    with torch.autocast(device_type=torch.device(device).type, enabled=False):
        for latent in fields():
            z = latent.to(device=device, dtype=dtype)
            x, observed = snapshot(z[:, :, :8])
            _, truth = snapshot(z)
            if observed.shape[2] != 57 or truth.shape[2] != 89:
                raise ValueError("Unknown latent or feature timeline")
            target = flatten(
                truth[:, :, 49:57].float() - observed[:, :, -TICKS:].float()
            )
            for mode in modes:
                design = predictors(x, mode).float()
                if mode not in sums:
                    zeros = design.new_zeros
                    dim = design.size(2)
                    sums[mode] = (
                        zeros((TICKS, dim, dim)),
                        zeros((TICKS, dim, target.size(2))),
                    )
                a, b = sums[mode]
                a.baddbmm_(design.mT, design)
                b.baddbmm_(design.mT, target)
    return Tail({mode: solve(*sums[mode]).to(dtype) for mode in modes})


class StartupOverlap:
    """Use two ordinary silent startup decodes, without a future call.

    The second decoder call sees z0 and z1. The third sees z1 and z2.
    Output ticks 49..56 of the second and 17..24 of the third refer to the
    same final eight positions of z1. They have different context. The
    target is only an approximation to an uncut decoder.
    """

    def __init__(self):
        self.count = 0
        self.hidden = self.observed = self.corrected = None

    def hook(self, module, args, out):
        self.count += 1
        if self.count == 1:
            if out.shape[2] != 25:
                raise ValueError("Expected a single starter block")
            return
        if self.count > 3 or out.shape[2] != 57:
            raise ValueError("Expected exactly two overlapping warm windows")
        if self.count == 2:
            (x,) = args
            self.hidden = x[:, :, -16:].clone()
            self.observed = out[:, :, -8:].clone()
        else:
            self.corrected = out[:, :, 17:25].clone()

    def fit(self):
        if self.count != 3 or self.corrected is None:
            raise ValueError("Incomplete warmup")
        # Reuse the same regularizer, predictors and clipping as the
        # independent noise calibration. Never retain RGB or fitted state
        # from another portrait.
        w = {}
        with torch.autocast(device_type=self.hidden.device.type, enabled=False):
            response = flatten(self.corrected.float() - self.observed.float())
            for mode in ("cycle", "deltas", "context"):
                u = predictors(self.hidden, mode).float()
                w[mode] = solve(u.mT @ u, u.mT @ response).to(self.hidden.dtype)
                del u
        self.hidden = self.observed = self.corrected = None
        return Tail(w)
