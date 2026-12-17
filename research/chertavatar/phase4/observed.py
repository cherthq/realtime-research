"""Condition torso queries on committed history and received acoustic rows.

The ordinary attention call is unchanged. The second read uses the same 96
K/V positions and a device mask, so the full-key placebo takes the same
kernel route as the short read. Only front-call video queries are blended.
"""

from collections import Counter

from .harmonic import mask
from .phaseangle import TOKENS

LAYERS = tuple(range(4, 36, 2))
METHODS = ("joint", "bodyRead", "aboveRead", "uniformRead", "frontRead", "fullRead")
FIELD = 4 * TOKENS


class Received:
    # The hook does not edit K/V, positional coordinates or the history rows.
    preserves_projections = True

    def __init__(self, device):
        import torch

        self.gate = torch.zeros(1, FIELD, 1, device=device, dtype=torch.bfloat16)
        self.allowed = torch.ones(1, 1, 1, 96, device=device, dtype=torch.bool)
        self.seen = set()

    def select(self, arm, maps=None):
        if arm in ("neutral", "joint"):
            self.gate.zero_()
        elif arm in METHODS and maps is not None:
            region = maps[int(arm == "aboveRead")]
            if arm == "uniformRead":
                self.gate.fill_(1)
            else:
                self.gate.view(4, TOKENS, 1).copy_(region.view(1, TOKENS, 1))
            if arm == "frontRead":
                self.gate[:, FIELD // 2 :].zero_()
        else:
            raise ValueError("Unrecognized region or missing location")
        self.allowed[..., 80:].fill_(arm in ("neutral", "joint", "fullRead"))

    def __call__(self, key, q, k, v, heads, value):
        from torch.nn.functional import scaled_dot_product_attention

        step, index = key
        layer, path = divmod(index, 4)
        if path != 2 or layer not in LAYERS or q.size(1) == FIELD // 2:
            return value
        if (
            k.shape != v.shape
            or k.shape[:2] != (1, 96)
            or q.shape != value.shape
            or q.size(0) != 1
            or q.size(1) not in (FIELD, 3 * FIELD)
            or step not in (0, 1)
        ):
            raise ValueError("Unrecognized acoustic, query or solver layout")
        self.seen.add((step, layer))

        def arrange(x):
            return x.view(1, x.size(1), heads, -1).transpose(1, 2)

        front = q[:, -FIELD:]
        read = (
            scaled_dot_product_attention(
                arrange(front), arrange(k), arrange(v), attn_mask=self.allowed
            )
            .transpose(1, 2)
            .reshape_as(front)
        )
        out = value.clone()
        out[:, -FIELD:] = out[:, -FIELD:].lerp(read, self.gate.to(read.dtype))
        return out


class Observed:
    natural = True
    methods = METHODS

    def __init__(self):
        self.hits = Counter()
        self.locations = {}

    def observe(self, b):
        from phase3.lip_attention import LipAudio

        LipAudio(b).check_layout(b)

    def load(self, data, who):
        import torch

        from phase3.lip_attention import location

        person = who.rsplit("-", 1)[1]
        if person not in self.locations:
            w = torch.as_tensor(mask(location(person)), device=self.b.device)
            self.locations[person] = (w, w.flip(0))
        self.maps = self.locations[person]
        return {"layers": LAYERS, "support": float(self.maps[0].sum())}

    def prime(self, b, args):
        from phase3.graphs import streaming

        self.engine = streaming(args)
        self.hook = self.engine.enhance = Received(b.device)
        self.engine.prime(b)
        if self.hook.seen != {(step, layer) for step in (0, 1) for layer in LAYERS}:
            raise ValueError("Not every cross attention layer ran at capture")

    def stage(self, arm):
        return self.engine

    def configure(self, runner, arm):
        self.hook.select(arm, self.maps)
        self.hits[arm] += 1

    def verify(self):
        return {"calls": dict(self.hits), "layers": LAYERS}
