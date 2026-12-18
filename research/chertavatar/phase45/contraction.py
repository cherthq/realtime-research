"""Optional per-code spatial-scale test on the original DC guard."""

from .exposure import Guard, compute, scale, spatial

FILTERS = ("contract", "extreme", "complement")
CANDIDATES = FILTERS[:2]
ARMS = ("plain", "weak", *FILTERS)


def activate(name, energy, distance):
    if name not in FILTERS:
        raise ValueError("Unknown energy screen")
    if energy.shape != distance.shape:
        raise ValueError("Each code must have its own distance")
    low = energy < 0.95
    if name == "complement":
        return ~low
    if name == "extreme":
        return low | (distance >= 0.45)
    return low


class Filtered(Guard):
    def __init__(self, anchor, name):
        super().__init__(anchor, "weak")
        if name not in FILTERS:
            raise ValueError(name)
        self.name = name

    def __call__(self, step, part, x):
        import torch

        if step != self.policy.step:
            return None
        y, departure, weight = compute(x, self.previous, self.source, self.policy)
        relative = scale(spatial(x.float())).flatten() / self.source[1]
        use = activate(self.name, relative, departure)
        self.values.append((departure, weight * use))
        return torch.where(use[:, None, None], y, x)
