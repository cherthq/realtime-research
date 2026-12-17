"""Regional temporal contrasts within the current pair of video codes.

This is a post-attention intervention. Mean and variation come from the
same region and the same half. Never mix a predicted tail into the front
pair here or rewrite the key/value tensors of the current layer.
"""

from collections import Counter

from .couple import Paired

ARMS = {
    "matched": (0, 0, False),
    "selfBody": (1, 0, False),
    "selfTop": (1, 0, True),
    "audioBody": (0, 1, False),
    "audioTop": (0, 1, True),
    "bothBody": (1, 1, False),
}
LAYERS = tuple(range(8, 36, 2))
AMOUNT = 0.25
H, W = 15, 20
AREA = H * W


def support(point):
    """Use only the first portrait on the 512 reference grid."""
    import numpy as np

    x, y, width = point
    if not (0 < x < 512 and 0 < y < 384 and 4 <= width < 256):
        raise ValueError("Invalid portrait")
    i, j = np.mgrid[:H, :W]
    # Horizontal shoulder extent narrows above the chest, avoiding the mouth.
    dy = (i + 0.5) * 384 / H - y
    dx = abs((j + 0.5) * 512 / W - x)
    extent = 105 + np.clip(0.4 * dy, 0, 65)
    mask = np.clip((extent - dx) / 44, 0, 1) * np.clip((dy - 52) / 48, 0, 1)
    if mask.sum() < 8 or (mask * mask[::-1]).any():
        raise ValueError("Shoulder area too small or overlapping")
    return mask.astype(np.float32)


def boost(value, gain):
    import torch

    if (
        value.ndim != 3
        or value.shape[0] != 1
        or value.shape[1] not in (2 * AREA, 4 * AREA, 10 * AREA, 12 * AREA)
        or gain.shape != (1, 1, 1, AREA, 1)
    ):
        raise ValueError("Expected the 640 video branch")
    # In eager layouts with history, the suffix has four or two fresh codes.
    count = 2 if value.size(1) in (2 * AREA, 10 * AREA) else 4
    n = count * AREA
    data = value[:, -n:].view(1, count // 2, 2, AREA, -1)
    a, b = data.float().unbind(2)
    variation = (b - a) * (0.5 * gain.squeeze(2))
    changed = torch.stack([a - variation, b + variation], 2)
    dst = value.clone()
    dst[:, -n:].copy_(changed.reshape(1, n, -1))
    return dst


class RegionalGain:
    preserves_projections = True

    def __init__(self, device):
        import torch

        self.gains = torch.zeros(
            (2, 1, 1, 1, AREA, 1), device=device, dtype=torch.float32
        )
        self.hits = Counter()

    def select(self, value):
        # The general runner initializes every ablation to neutral.
        if value not in (0.0, "neutral"):
            raise ValueError("Unexpected initialization")
        self.gains.zero_()

    def stage(self, arm, mask):
        g, a, flip = ARMS[arm]
        field = mask.flip(0) if flip else mask
        for target, factor in zip(self.gains, (g, a), strict=True):
            target.copy_(field.reshape_as(target) * (AMOUNT * factor))

    def __call__(self, key, q, k, v, heads, value):
        layer, path = divmod(key[1], 4)
        if layer not in LAYERS or path not in (0, 2):
            return value
        if k.size(1) != (3 * 4 * AREA if path == 0 else 96):
            return value
        self.hits[key[0], layer, path] += 1
        return boost(value, self.gains[path // 2])


class MotionGrid(Paired):
    def __init__(self):
        super().__init__(640)
        self.methods = tuple(ARMS)
        self.maps = {}
        self.stages = Counter()

    def load(self, data, key):
        import torch

        from phase3.lip_attention import location

        person = key.rsplit("-", 1)[-1]
        if person not in self.maps:
            mask = support(location(person))
            self.maps[person] = torch.as_tensor(mask, device=self.b.device)
        self.mask = self.maps[person]
        return {"gain": AMOUNT, "layers": LAYERS}

    def prime(self, b, args):
        self.change = RegionalGain(b.device)
        super().prime(b, args)

    def configure(self, runner, arm):
        super().configure(runner, arm)
        self.change.stage(arm, self.mask)
        self.stages[arm] += 1

    def verify(self):
        required = {(s, i, p) for s in (0, 1) for i in LAYERS for p in (0, 2)}
        if set(self.change.hits) != required:
            raise RuntimeError("Missing layer, denoising step or attention path")
        return {
            **super().verify(),
            "stages": dict(self.stages),
            "layers": LAYERS,
            "gain": AMOUNT,
            "arms": ARMS,
            "sites": len(required),
        }
