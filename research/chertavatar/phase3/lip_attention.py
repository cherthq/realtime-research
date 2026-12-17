"""Restrict the audio neighborhood of a few lip-region queries only.

Coarse, portrait-specific prior from the input still. The three-by-three
stencil moves with neither the future video nor the conditioning sound.
The equal-weight, spatially displaced control tests whether location matters.
"""

import json

import torch
from torch.nn.functional import scaled_dot_product_attention

from .locality import LocalAudio, window

# Strength, past-only neighborhood, shift the stencil up three rows.
ARMS = {
    "lip0": (0.0, False, False),
    "lipSoft": (0.5, False, False),
    "lipFull": (1.0, False, False),
    "lipPast": (1.0, True, False),
    "lipAbove": (1.0, False, True),
}
HEIGHT, WIDTH, AREA = 12, 16, 192
N = 9


def placement(region, device):
    """Order is time-major, then row-major, checked on the actual patchifier."""
    x, y, w = region
    if not (0 <= x < 512 and 0 <= y < 384 and 4 <= w < 256):
        raise ValueError("Invalid region or missing landmarks")
    px, py = int(x // 32), int(y // 32)
    if not (0 < px < WIDTH - 1 and 3 < py < HEIGHT - 1):
        raise ValueError("Both matched stencils must fit this portrait")
    a = torch.arange(-1, 2, device=device)
    dy, dx = torch.meshgrid(a, a, indexing="ij")
    cols, rows = px + dx.flatten(), py + dy.flatten()
    # Taper outer cells. Both arms use identical weights, including
    # fractional offsets relative to the center of the still's mouth.
    sigma = min(max(w / 64, 0.65), 1.18)
    d2 = (cols + 0.5 - x / 32).square() + (rows + 0.5 - y / 32).square()
    radius = torch.exp(-0.5 * (d2 - d2.min()) / sigma**2)
    pts = (cols + WIDTH * rows)[None] + torch.arange(4, device=device)[:, None] * AREA
    return pts.flatten(), radius.repeat(4).view(1, -1, 1)


def location(who):
    import fixed as f
    from inputs import digest

    root = f.ROOT.parent / "lipsroi"
    data = json.loads((root / "regions.json").read_text())
    checked = json.loads((root / "complete.json").read_text())
    rec = data[who]
    if not (
        checked["lips"]
        and checked["images"] == len(data)
        and rec["sha"] == digest(f.REPO / "realtime" / "demo-avatars" / (who + ".png"))
        and rec["region"] is not None
    ):
        raise ValueError("Mouth location no longer matches the calibrated portrait")
    return tuple(rec["region"])


def load_location(b, who):
    return placement(location(who), b.device)


class LipAudio(LocalAudio):
    def __init__(self, b):
        device = b.device
        self.masks = tuple(x.repeat_interleave(N, dim=0) for x in window(device))
        self.weight = torch.zeros(1, 4 * N, 1, device=device)
        self.index = torch.arange(4 * N, device=device)
        self.key_mask = self.masks[0].clone()
        self.current = None

    def check_layout(self, b):
        z = torch.arange(4 * AREA, device=b.device, dtype=torch.float32)
        patches = b.pipeline.pipeline_components.video_patchifier.patchify(
            z.view(1, 1, 4, HEIGHT, WIDTH)
        )
        if patches.shape != (1, 4 * AREA, 1) or not torch.equal(patches.flatten(), z):
            raise ValueError("Mouth coordinates need a time-major patchifier")

    def attach(self, location):
        self.current = location

    def select(self, method):
        strength, past, high = ARMS[method]
        if self.current is None:
            raise ValueError("Missing source position")
        indices, weights = self.current
        self.index.copy_(indices - (3 * WIDTH if high else 0))
        self.weight.copy_(weights * strength)
        self.key_mask.copy_(self.masks[int(past)])

    def __call__(self, key, q, k, v, heads, value):
        layer, path = divmod(key[1], 4)
        if path != 2 or layer not in range(8, 36, 2) or k.size(1) != 96:
            return value
        n = min(q.size(1), 4 * AREA)
        if n not in (2 * AREA, 4 * AREA) or q.size(0) != 1 or q.shape != value.shape:
            raise ValueError("Unexpected query layout")
        m = (n // AREA) * N
        ids = self.index[-m:] + (q.size(1) - 4 * AREA)

        def arrange(x):
            return x.view(1, x.size(1), heads, -1).transpose(1, 2)

        small = q.index_select(1, ids)
        y = (
            scaled_dot_product_attention(
                arrange(small), arrange(k), arrange(v), attn_mask=self.key_mask[-m:]
            )
            .transpose(1, 2)
            .reshape_as(small)
        )
        before = value.index_select(1, ids)
        correction = (y.float() - before.float()) * self.weight[:, -m:]
        return value.index_copy(1, ids, (before.float() + correction).to(value.dtype))
