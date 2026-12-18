"""Bounded perturbation of an existing prediction. No added solver steps."""

from functools import partial

ARMS = {"plain": None}
for source in ("prior", "within"):
    for suffix, weight, shifted in (
        ("25", 0.25, False),
        ("50", 0.5, False),
        ("neg", -0.5, False),
        ("away", 0.5, True),
    ):
        ARMS[source + suffix] = (source, weight, shifted)


def update(x, past, mask, source, weight):
    from .exposure import scale, spatial

    if x.shape != (2, 192, 128) or past.shape != x.shape or mask.shape != (1, 192, 1):
        raise ValueError("Expected current packet and past pair at 512 x 384")
    if source not in ("prior", "within"):
        raise ValueError("Unknown temporal residual")
    a, b = x.float(), past.float()
    difference = a - (b if source == "prior" else a).mean(0, keepdim=True)
    local = (mask * difference).sum(1, keepdim=True) / mask.sum().clamp_min(1e-6)
    delta = weight * mask * (difference - local)
    limit = 0.06 * scale(spatial(b)).mean()
    return (a + delta * (limit / scale(delta)).clamp_max(1)).to(x.dtype)


def intervene(t, part, x, *, past, mask, source, weight):
    if t not in (0, 1, 2, 3) or part not in (0, 1):
        raise ValueError("Wrong split step")
    if t < 2:
        return update(x, past, mask, source, weight)
    return None


class Pulse:
    def __init__(self, portrait, device):
        import torch

        from phase3.lip_attention import location
        from .profiles import eye_region
        from .field import fields

        zones = fields(eye_region(portrait), location(portrait))
        self.weights = tuple(
            torch.as_tensor(zones[k], device=device).reshape(1, 192, 1)
            for k in ("upper", "offupper")
        )

    def pair(self, r, previous, x, i, arm):
        from .timing import pair
        from .probe import observe, order

        policy = ARMS[arm]
        if policy is None:
            return pair(r, previous, x, i, "plain")
        source, weight, shifted = policy
        old = order(previous.state[5][0])[-2:].clone()
        hook = partial(
            intervene,
            past=old,
            mask=self.weights[int(shifted)],
            source=source,
            weight=weight,
        )
        with observe(True, hook):
            y, one, two, meta = pair(r, previous, x, i, "plain")
        return y, one, two, dict(meta, source=source, gain=weight, shifted=shifted)
