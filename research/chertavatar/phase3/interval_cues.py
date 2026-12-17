"""Inject a quiet text read into silent *video* positions in a mixed packet.

No separate forward through the denoiser. Use the normal and the frozen
quiet text projections at one solver step. Only active visual queries have
a second attention read. The history queries and padded suffix retain the
original outputs here. Later denoising layers can still mix the result.
"""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import numpy as np
import torch

from .phaseclock import quiet_groups
from .regions import GAINS, REGIONAL

SPATIAL = 12 * 16
WINDOW = 2 * SPATIAL
LAYERS = range(16, 32)
# Scalar gain, pre-onset intervals only
ARMS = {
    "cue0": (0.0, False),
    "cueSoft": (0.5, False),
    "cueFull": (1.0, False),
    "cueBefore": (1.0, True),
    "joint0": (0.0, False),
    "jointCue": (1.0, False),
    **dict.fromkeys(REGIONAL, (1.0, False)),
}


def classify(packet):
    if packet.dtype != np.int16 or packet.shape != (23, 1920):
        raise ValueError("Expected two latent intervals plus seven ticks")
    power = np.square(packet[:16].astype(np.float32)).mean(axis=1)
    quiet = power < (32768**2 * 10.0 ** (-48.0 / 10))
    return tuple(bool(x.all()) for x in quiet.reshape(2, 8)), quiet_groups(packet)


def section(size):
    if size == 12 * SPATIAL:
        return slice(8 * SPATIAL, 10 * SPATIAL)
    if size in (4 * SPATIAL, 2 * SPATIAL):
        return slice(0, WINDOW)
    raise ValueError("Expected reference, front or continuation layout")


class IntervalCue:
    """Dedicated, non-swapping projection bank. One serialized GPU owner."""

    def __init__(self, device):
        # All graph loads refer to this fixed address, never a new allocation.
        self.mask = torch.zeros(1, 2, 1, 1, device=device)
        self.ones = torch.tensor(
            [[0, 0], [1, 0], [0, 1], [1, 1]], device=device, dtype=torch.float32
        )
        self.pending = 0, 0.0

    def stage(self, name, packet):
        level, before = ARMS[name]
        idle, lead = classify(packet)
        a, b = lead if before else idle
        self.pending = int(a) + 2 * int(b), level

    def select(self, profile):
        if profile not in ("quiet", "speaking", "onset"):
            raise ValueError("Unknown speech state")
        code, gain = self.pending
        self.mask.copy_(self.ones[0 if profile == "quiet" else code].view_as(self.mask))
        self.mask.mul_(gain)
        self.pending = 0, 0.0

    def wrap(self, original, quiet_k, quiet_v):
        def read(q, k, v, heads, mask=None):
            if (
                mask is not None
                or q.shape[0] != 1
                or k.shape != quiet_k.shape
                or v.shape != quiet_v.shape
                or q.dtype != quiet_k.dtype
                or v.dtype != quiet_v.dtype
            ):
                raise ValueError("Unsupported text attention layout or mask")
            base = original(q, k, v, heads, mask)
            active = section(q.size(1))
            alternate = original(q[:, active], quiet_k, quiet_v, heads, None)
            old = base[:, active].reshape(1, 2, SPATIAL, -1)
            new = alternate.reshape_as(old)
            mixed = torch.lerp(old.float(), new.float(), self.mask)
            # Unselected groups must retain the original bits.
            corrected = torch.where(self.mask > 0, mixed.to(old.dtype), old)
            base[:, active].copy_(corrected.flatten(1, 2))
            return base

        return read

    def projected(self, bank, offset):
        return bank.source["quiet"][offset]

    @contextmanager
    def install(self, model, bank, step):
        if (
            step not in (0, 1)
            or bank.exchange is not None
            or len(bank.source["quiet"]) != 48 * 8
            or len(model.transformer_blocks) != 48
        ):
            raise ValueError("Expected the frozen, separate quiet bank")
        with ExitStack() as hooks:
            for layer in getattr(self, "layers", LAYERS):
                text = model.transformer_blocks[layer].attn2
                if not isinstance(text.k_norm, torch.nn.Identity):
                    raise TypeError("Use pre-normalized keys")
                offset = 8 * layer + step
                k = self.projected(bank, offset)
                v = self.projected(bank, offset + 2)
                hooks.enter_context(
                    patch.object(
                        text,
                        "attention_function",
                        self.wrap(text.attention_function, k, v),
                    )
                )
            yield


class RegionCue(IntervalCue):
    """Keep one mask address throughout graph capture and every replay."""

    def __init__(self, device, *, long_pause=False):
        super().__init__(device)
        self.mask = torch.zeros((1, 2, SPATIAL, 1), device=device)
        self.attenuation = {
            name: torch.tensor(
                [[a if i & 1 else b, a if i & 2 else b] for i in range(4)],
                dtype=torch.float32,
                device=device,
            )
            for name, (a, b) in GAINS.items()
        }
        self.lead = 0
        self.long_pause = long_pause
        self.target = None
        self.regions = None
        self.pending_name = None
        self.held = {}
        self.bound = False

    def materialize(self, region):
        from .regions import maps

        return {
            name: torch.tensor(a.reshape(1, 1, SPATIAL, 1), device=self.mask.device)
            for name, a in maps(region).items()
        }

    def projected(self, bank, offset):
        value = super().projected(bank, offset)
        if not self.long_pause:
            return value
        # The alternative text is encoded before the text encoder leaves
        # the GPU, but projected only after the shared graph has been primed.
        if offset not in self.held:
            self.held[offset] = value.clone()
        return self.held[offset]

    def bind(self, bank):
        if not self.long_pause or self.bound or len(self.held) != len(LAYERS) * 4:
            raise ValueError("Prime both steps first and bind the listener once")
        source = bank.source["attendMiddle"]
        if all(torch.equal(x, source[i]) for i, x in self.held.items()):
            raise ValueError("Expected distinct text projections")
        for i, slot in self.held.items():
            slot.copy_(source[i])
        self.bound = True

    def stage(self, name, packet):
        if self.long_pause:
            raise ValueError("Wrong cue policy")
        super().stage(name, packet)
        self.lead = 0
        if name in GAINS:
            a, b = quiet_groups(packet)
            self.lead = int(a) + 2 * int(b)
        self.pending_name = name

    def arm(self, name, regions):
        if not self.long_pause or not self.bound:
            raise ValueError("No listener installed")
        self.pending_name = name
        self.regions = regions

    def select(self, profile):
        if profile not in ("quiet", "speaking", "onset"):
            raise ValueError("Unsupported profile")
        name = self.pending_name
        self.pending_name = None
        if self.long_pause:
            self.mask.zero_()
            if profile == "quiet" and name and self.regions is not None:
                self.mask.copy_(self.regions[name])
            self.regions = None
            return
        code, gain = self.pending
        self.pending = (0, 0.0)
        self.mask.copy_(self.ones[0 if profile == "quiet" else code].view(1, 2, 1, 1))
        if name in GAINS:
            self.mask.mul_(self.regions["mouthCue"])
            self.mask.mul_(self.attenuation[name][self.lead].view(1, 2, 1, 1))
        elif name in REGIONAL:
            self.mask.mul_(self.regions[name])
        self.mask.mul_(gain)
