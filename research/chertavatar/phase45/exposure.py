"""A per-code check on a clean video estimate before its Euler update.

A large shift in the spatial mean predicts dark frames in the development
trace. Penalize a coherent change across the 192 spatial tokens. The DC
rule adds the *same vector* everywhere. Its correction cannot reshape a
face in latent space, although the nonlinear decoder can still change it.
No fall-through to a copied image. No access to a subsequent code.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    start: float
    full: float
    step: int
    kind: str


RULES = {
    "plain": None,
    "rare": Rule(0.33, 0.41, 3, "mean"),
    "weak": Rule(0.27, 0.42, 3, "mean"),
    "endpoint": Rule(0.23, 0.38, 3, "mean"),
    "estimate": Rule(0.23, 0.38, 2, "mean"),
    "early": Rule(0.23, 0.38, 1, "mean"),
    "spread": Rule(0.23, 0.38, 2, "spread"),
    "damp": Rule(0.23, 0.38, 2, "previous"),
    "wrong": Rule(0.23, 0.38, 2, "rotate"),
    "fixed": Rule(0.23, 0.38, 2, "fixed"),
}


def scale(x):
    return x.square().mean((1, 2), keepdim=True).clamp_min(1e-10).sqrt()


def spatial(x):
    return x - x.mean(1, keepdim=True)


def norm(ref):
    first = ref.float()
    return (
        first.mean((0, 1), keepdim=True),
        scale(spatial(first)).mean().clamp_min(1e-3),
    )


def compute(prediction, prior, source, rule):
    """Operate on [time,space,channel]. The weight is independent for each code."""
    import torch

    x = prediction.float()
    base, radius = source
    if x.ndim != 3 or x.shape[2] != base.shape[2] or prior.shape != (1, *x.shape[1:]):
        raise ValueError("Invalid reference layout")
    delta = x.mean(1, keepdim=True) - base
    ratio = scale(delta) / radius
    w = ((ratio - rule.start) / (rule.full - rule.start)).clamp(0, 1)
    w = (w * w) * (3.0 - 2.0 * w)
    # A moving head can also shift the mean. Preserve a small mean displacement.
    change = -(1.0 - 0.12 / ratio.clamp_min(0.12)) * delta
    if rule.kind == "spread":
        # A dimming trajectory can also lose spatial contrast. Limit the
        # multiplicative response to avoid amplifying an almost flat field.
        ac = spatial(x)
        change = change + ((radius / scale(ac)).clamp(0.85, 1.30) - 1.0) * ac
    elif rule.kind == "previous":
        # Deliberately stronger local control, compared with a DC-only action.
        # If it smooths out speech we should reject it.
        change = 0.70 * change + 0.30 * (prior.float() - x)
    elif rule.kind == "rotate":
        change = change.roll(17, 2)
    elif rule.kind == "fixed":
        change = -delta
        w = torch.full_like(w, 0.15)
    elif rule.kind != "mean":
        raise ValueError("Invalid correction")
    return (
        torch.where(w > 0, x + w * change, x).to(prediction.dtype),
        ratio.flatten(),
        w.flatten(),
    )


class Guard:
    """The fixed reference and previous complete block are checkpoint data.

    In a split block both calls see the previous whole state, never a future
    packet. Replaying a suffix does not need to rewind a running estimator.
    """

    def __init__(self, anchor, name):
        self.source = norm(anchor)
        self.policy = RULES[name]
        self.name = name
        self.values = []
        self.previous = None

    def reset(self, history):
        self.values = []
        self.previous = history[-1:].float()

    def __call__(self, step, part, x):
        if self.policy is None or step < self.policy.step:
            return None
        y, distance, weight = compute(x, self.previous, self.source, self.policy)
        self.values.append((distance, weight))
        return y

    def info(self):
        if not self.values:
            return {"actions": 0, "strength": 0.0, "score": 0.0}
        import torch

        v, w = (torch.cat(col) for col in zip(*self.values, strict=True))
        n, amt, score = torch.stack(((w > 0).sum(), w.sum(), v.max())).cpu().tolist()
        return {"actions": int(n), "strength": float(amt), "score": float(score)}
