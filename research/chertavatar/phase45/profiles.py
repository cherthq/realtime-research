"""Project an auxiliary visual instruction once, before capturing the renderer."""

import json
from unittest.mock import patch

import fixed as f
import numpy as np
import torch
from inputs import digest

from phase3 import attentive
from phase3.engine import Renderer
from phase3.graphs import GraphEngine
from phase3.lip_attention import location

from .field import ACTIVE, action, fields
from .route import LocalRead


def extra(kind):
    cue = {"eyes": attentive.LISTENER, "posture": ACTIVE}[kind]
    with patch.object(attentive, "LISTENER", cue):
        return attentive.prepare()


def eye_region(who):
    p = f.ROOT.parent / "regions"
    src = json.loads((p / "regions.json").read_text())
    rec = src[who]
    if (
        len(src) != 10
        or rec["sha"] != digest(f.REPO / "realtime" / "demo-avatars" / (who + ".png"))
        or not rec["region"]
    ):
        raise ValueError("Eye location does not match the input")
    return rec["region"]


class PortraitRead(LocalRead):
    def __init__(self, b, args, context):
        super().__init__(b.device, args.steps, args.layer)
        self.kind = args.kind
        if not 0 <= args.layer <= 44:
            raise ValueError("Choose four adjacent video attention layers")
        helper = GraphEngine(freeze_text=True, normalized_text=True)
        helper.model = b.modules.transformer.velocity_model
        old = f.take(b)
        try:
            with (
                patch.dict(b.prompt_contexts, speaking=context),
                helper.capture_text(b),
            ):
                Renderer(b).render(np.zeros(23 * f.FS, np.int16), 1, "speaking")
                helper.text.freeze()
                for i in self.layers:
                    key, val = helper.text.projections[4 * i : 4 * i + 2]
                    for step in range(self.steps):
                        self.bound_rows[step, i] = (
                            key.outputs["speaking", step].clone(),
                            val.outputs["speaking", step].clone(),
                        )
        finally:
            f.put(b, old)
        if len(self.bound_rows) != 4 * self.steps:
            raise RuntimeError("Incomplete alternate bank")

    def reset(self, portrait):
        zones = fields(eye_region(portrait), location(portrait))
        self.tones = {
            name: torch.as_tensor(v, device=self.mask.device).view(1, 1, 192, 1)
            for name, v in zones.items()
        }
        self.fills = {}

    def action(self, policy, packet, profile):
        return action(policy, self.kind, packet, profile, self.steps)
