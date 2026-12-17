"""A small, cross-fitted output layer for the last eight pictures of a decode.

The teacher and candidate need to share *all* committed video codes. No
uncommitted frames go into the fit as predictors. Only the terminal
patch projection changes. Motion, history and the next checkpoint never
observe the change. The normal equations stay on the calibration side.
"""

from dataclasses import dataclass

TICKS = 8

# Predictor, applied fraction of residual, use a one-sided feature correction.
ARMS = {
    "window": (None, 0.0, False),
    "match": (None, 0.0, True),
    "constant": ("constant", 1.0, False),
    "shuffle": ("shuffle", 1.0, False),
    "aligned": ("aligned", 1.0, False),
    "spatial": ("spatial", 1.0, False),
    "half": ("spatial", 0.5, False),
    "dual": ("spatial", 1.0, True),
}
LABELS = tuple(dict.fromkeys(k for k, _, _ in ARMS.values() if k))
RIDGE = 0.08
# Values are in normalized, pre-quantization intensity units.
LIMIT = 16 / 255


def design(x, spatial):
    """One set of tap weights per subframe phase and RGB subpixel."""
    import torch
    from torch.nn import functional as F

    from phase3.repair import flatten

    if x.ndim != 5 or x.shape[0] != 1 or x.shape[2] < 2 * TICKS:
        raise ValueError("Missing context or invalid width")
    current = x[:, :, -TICKS:]
    fields = [
        torch.ones_like(current[:, :1]),
        current,
        current - x[:, :, -TICKS - 1 : -1],
        current - x[:, :, -2 * TICKS : -TICKS],
    ]
    if spatial:
        plane = current[0].transpose(0, 1)
        pool = F.avg_pool2d(plane, 3, stride=1, padding=1, count_include_pad=False)
        fields.append(current - pool.transpose(0, 1).unsqueeze(0))
    return flatten(torch.cat(fields, dim=1))


@dataclass(frozen=True)
class EndCorrection:
    weights: dict

    def apply(self, mode, features, output):
        import torch

        if (
            features.ndim != 5
            or output.ndim != 5
            or output.shape[0] != 1
            or output.shape[2] != features.shape[2]
            or output.shape[-2:] != features.shape[-2:]
        ):
            raise ValueError("The patch projection changed geometry")
        kind, gain, _ = ARMS[mode]
        if kind is None:
            return output
        w = self.weights[kind]
        channels, n, h, width = output.shape[1:]
        if n not in (17, 33) or w.shape[::2] != (TICKS, channels):
            raise ValueError("Use only at a true end of the decoder")
        if kind == "constant":
            value = w.expand(-1, h * width, -1)
        else:
            data = design(features, kind != "aligned")
            if w.size(1) != data.size(2):
                raise ValueError("Wrong decoder feature width")
            value = torch.bmm(data.to(w.dtype), w)
        delta = (
            value.reshape(TICKS, h, width, channels).permute(3, 0, 1, 2) * gain
        ).clamp(-LIMIT, LIMIT)
        output[0, :, -TICKS:].add_(delta)
        return output

    def hook(self, mode):
        def correct(module, args, output):
            return self.apply(mode, args[0], output)

        return correct


class Fit:
    """Accumulate only second moments from one split of calibration portraits."""

    def __init__(self):
        self.gram = self.pairs = None
        self.names = set()
        self.groups = 0
        self.width = 0

    def observe(self, name, features, observed, target):
        import torch

        from phase3.repair import flatten

        # target has eight output phases from the continuous, uncut decode.
        if (
            observed[:, :, -TICKS:].shape != target.shape
            or observed.shape[2] != features.shape[2]
            or observed.shape[2] not in (17, 33)
            or features.shape[-2:] != target.shape[-2:]
        ):
            raise ValueError("Unaligned temporal fit")
        with torch.autocast(device_type=features.device.type, enabled=False):
            x = design(features, True).float()
            delta = target.float() - observed[:, :, -TICKS:].float()
            y = flatten(delta)
            both = torch.cat(
                [y, flatten(delta.roll(delta.size(-1) // 2, dims=-1))], dim=2
            )
            a = x.transpose(1, 2)
            if self.gram is None:
                self.gram = torch.bmm(a, x)
                self.pairs = torch.bmm(a, both)
                self.width = 1 + 3 * features.size(1)
            else:
                self.gram.baddbmm_(a, x)
                self.pairs.baddbmm_(a, both)
            self.groups += 1
            self.names.add(name)

    def finish(self, sources, held, count, *, dtype):
        import torch

        from phase3.repair import solve

        sources = set(sources)
        if (
            sources != self.names
            or sources.intersection(held)
            or not sources
            or count != self.groups
        ):
            raise ValueError("Training and evaluation must be separate and complete")
        with torch.autocast(device_type=self.gram.device.type, enabled=False):
            gram = self.gram
            real, rolled = self.pairs.chunk(2, dim=-1)
            w = {
                "constant": real[:, :1] / gram[:, :1, :1],
                "aligned": solve(
                    gram[:, : self.width, : self.width],
                    real[:, : self.width],
                    ridge=RIDGE,
                ),
                "spatial": solve(gram, real, ridge=RIDGE),
                "shuffle": solve(gram, rolled, ridge=RIDGE),
            }
            if set(w) != set(LABELS) or not all(
                torch.isfinite(v).all() for v in w.values()
            ):
                raise ValueError("Fit diverged")
            return EndCorrection({k: v.contiguous().to(dtype) for k, v in w.items()})
