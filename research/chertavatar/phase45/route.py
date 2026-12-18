"""Read a local quiet condition at selected solver levels and spatial sites."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from phase3.interval_cues import RegionCue
from phase3.lip_attention import location

from .gate import mask


class LocalRead(RegionCue):
    comparison = "quiet"

    def __init__(self, device, steps, lo=28):
        super().__init__(device)
        self.steps = steps
        self.layers = range(lo, lo + 4)
        self.gates = tuple(torch.zeros_like(self.mask) for _ in range(steps))
        self.bound_rows = {}
        self.tones = {}
        self.arms = Counter()
        self.writes = Counter()
        self.fills = {}
        self.task = None

    def reset(self, portrait):
        self.tones = self.materialize(location(portrait))
        self.fills = {}

    def prepare(self, policy, packet):
        if self.task:
            raise ValueError("Previous policy was not consumed")
        self.task = policy, packet.reshape(23, 1920)

    def select(self, profile):
        if not self.task:
            for gate in self.gates:
                gate.zero_()
            return
        policy, packet = self.task
        self.task = None
        zone, weights = self.action(policy, packet, profile)
        self.arms[policy] += 1
        self.writes[policy] += float(weights.sum())
        for gate, w in zip(self.gates, weights, strict=True):
            idx = (zone, *w.tolist())
            if idx not in self.fills:
                self.fills[idx] = self.tones[zone] * torch.as_tensor(
                    w, device=gate.device
                ).view(1, 2, 1, 1)
            gate.copy_(self.fills[idx])

    def action(self, policy, packet, profile):
        zone = "aboveCue" if policy == "shift" else "mouthCue"
        return zone, mask(policy, profile, packet, self.steps)

    @contextmanager
    def install(self, model, bank, step):
        if step not in range(self.steps) or len(bank.active) != 48 * self.steps * 4:
            raise ValueError("Wrong number of captured step entries")
        with ExitStack() as stack:
            stack.enter_context(patch.object(self, "mask", self.gates[step]))
            for i in self.layers:
                text = model.transformer_blocks[i].attn2
                if not isinstance(text.k_norm, torch.nn.Identity):
                    raise TypeError("Need pre-normalized keys")
                # A profile swap moves contents between addresses. Snapshot
                # each comparison pair before the first swap, ahead of capture.
                key = (step, i)
                if key not in self.bound_rows:
                    if bank.switches:
                        raise ValueError("Late extra projection")
                    off = i * 4 * self.steps + step
                    # Swap-backed banks omit the currently resident profile
                    # from source. These must be clones before the first swap.
                    rows = (
                        bank.active
                        if bank.profile == self.comparison
                        else bank.source[self.comparison]
                    )
                    self.bound_rows[key] = tuple(
                        rows[off + j].clone() for j in [0, self.steps]
                    )
                k, v = self.bound_rows[key]
                stack.enter_context(
                    patch.object(
                        text,
                        "attention_function",
                        self.wrap(text.attention_function, k, v),
                    )
                )
            yield
