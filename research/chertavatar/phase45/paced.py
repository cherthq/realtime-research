"""Real-time replay through the actual H100, encoder and local playout sink.

No network connection, API call or model generation for the dialogue agent.
Use the original provider waveform, receipt times and marker. Distinguish a
search acknowledgment from a substantive answer and the startup from speech.
"""

from functools import partial
from types import SimpleNamespace

import fixed as f
import numpy as np
import torch
from research.chertavatar.phase2 import pace
from research.chertavatar.phase2.audio import MARGIN
from research.chertavatar.phase2.resident import SessionBank

from phase3 import thermal
from phase3.engine import Renderer
from phase4.deferred import install

from . import inbox
from .baseline import engine, pose
from .delivery import schedule
from .sequence import FS
from .update import Progressive


class Refresh(Renderer):
    def __init__(self, b, step, look, *, graph, owner):
        if step != 16:
            raise ValueError("Need half blocks")
        super().__init__(b, engine=graph, trim=False)
        self.look = look
        self.owner = owner

    def render(self, observed, epoch, profile, *, idle_pair=False, stop=None):
        box = self.owner.live
        prior = self.cursor
        if box is None or len(prior.state[3]) != 32 * FS or not np.any(observed):
            return super().render(
                observed, epoch, profile, idle_pair=idle_pair, stop=stop
            )
        if (
            idle_pair
            or self.look
            or box.start != prior.position
            or epoch != box.epoch
            or not np.array_equal(box.prefix, observed)
        ):
            raise ValueError("Receipt ownership error")
        offer = inbox.Receipt(box, len(prior.pcm) // FS)
        update = Progressive(self.b, offer)
        y = update.render(
            self,
            observed,
            dispatch=super().render,
            epoch=epoch,
            profile=profile,
            stop=stop,
        )
        pcm = self.b.audio_left[-16 * FS :] if offer.side else self.cursor.pcm
        if not np.array_equal(pcm, observed):
            raise RuntimeError("Presentation samples changed")
        f.append(
            "updates.jsonl",
            {
                "turn": self.owner.turn,
                "i": box.start // FS,
                "side": offer.side,
                "heard": offer.offsets,
                "updates": update.updated,
                "seen": offer.seen,
                "at": offer.elapsed,
            },
        )
        return y


POLICY = {
    "base7": ("stream7", "control"),
    "base0": ("stream0", "control"),
    "plan7": ("stream7", "bound80"),
    "slot7": ("stream7", "slotBound"),
    "plan0": ("stream0", "bound80"),
    "flow0": ("stream0", "bound80"),
    "free0": ("stream0", "control"),
}


class Four:
    def __init__(self):
        self.owner = SimpleNamespace(live=None, turn=0)
        self.ready = None
        self.graph = None

    def prepare(self, b):
        pose(b, "call07", 12029)
        # Aborted suffixes must never share an ordered CUDA graph pool.
        self.graph, ms = f.timed(
            partial(engine, b, serial=False, preflight=True, resident=True)
        )
        install(self.graph)
        torch.cuda.empty_cache()
        self.ready = thermal.sample()
        f.write("factory.json", {"graph_ms": ms, "steps": 4, "policies": POLICY})
        owner = partial(Refresh, graph=self.graph, owner=self.owner)
        bank = partial(SessionBank, factory=owner)
        return {key: (value[0], bank) for key, value in POLICY.items()}

    def tune(self, name, runner):
        if self.owner.live is not None:
            raise RuntimeError("Orphaned mailbox")
        self.owner.turn += 1
        runner.listening_cues = True
        if name in ("flow0", "free0"):
            inbox.attach(runner, self.owner)
        if name.endswith("0"):
            inbox.filter_side(runner, MARGIN)
        # Rounded up from the pre-confirmation four-step split estimates.
        schedule(POLICY[name][1], (0.47, 0.33))(runner)
        if self.owner.turn % 4 == 0:
            thermal.verify(self.ready, thermal.sample())


def main():
    t = Four()
    pace.main(extra=tuple(POLICY), prepare=t.prepare, tune=t.tune, steps=4)
    if t.ready is not None:
        thermal.verify(t.ready, thermal.sample())
    else:
        f.write("complete.json", {"inputs_only": True, "turns": 0})


if __name__ == "__main__":
    main()
