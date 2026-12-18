"""Test an acoustic correction on replayed, actually delivered cuts. No phone or API."""

from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import fixed as f
import numpy as np
import torch
from research.chertavatar.phase2.resident import SessionBank

from phase3 import thermal

from . import cut_epoch, paced, unheard
from .sequence import FS


class CutBank(SessionBank):
    def __init__(self, *args, control, **kwargs):
        super().__init__(*args, **kwargs)
        self.run = control.trial
        self.left = {}

    @torch.inference_mode()
    def render(self, audio, request):
        if request.session is not self.session:
            raise ValueError("Foreign worker")
        if request.stop is not None and request.stop.is_set():
            return super().render(audio, request)
        self.left = {k: v for k, v in self.left.items() if k in request.retain}
        parent = request.parent
        checkpoint = self.saved.get(parent)
        trial = self.run
        signal = trial.signal
        if (
            signal is not None
            and signal.matches(self.session, parent, audio.epoch)
            and trial.apply
            and not trial.applied
        ):
            if checkpoint is None or len(checkpoint.pcm) or parent not in self.left:
                raise ValueError("Missing published second half")
            prev, expected = self.left[parent]
            h = checkpoint.state
            if h[0] != parent.position or not np.array_equal(h[3], expected):
                raise RuntimeError("Mismatched active history")
            if np.any(expected[cut_epoch.HALF + signal.heard :]):
                prev = prev.copy()
                fresh, ms = f.timed(
                    cut_epoch.update,
                    h,
                    signal.heard,
                    lambda x: unheard.projection(self.b, prev, x),
                )
                if fresh[5][0] is not h[5][0] or fresh[-1] is not h[-1]:
                    raise RuntimeError("Visual state changed")
                self.saved[parent] = replace(checkpoint, state=fresh)
                trial.applied = True
                trial.cost = ms
            else:
                trial.empty = True
        batches = super().render(audio, request)
        if (
            checkpoint
            and len(checkpoint.pcm) == 16 * FS
            and audio.response_id != "idle"
        ):
            if len(request.children) != 1 or len(audio.pcm) != 16 * FS:
                raise RuntimeError("Illegal paired second half")
            self.left[request.children[0]] = (
                checkpoint.state[3].copy(),
                np.concatenate((checkpoint.pcm, audio.pcm)),
            )
        return batches


def attach(runner, trial):
    call = runner.worker
    send = call.send_json

    async def capture(event):
        await send(event)
        if "cancel" not in event or call.playback_cut is None:
            return
        if trial.signal is not None:
            raise ValueError("Repeated cut")
        trial.signal = cut_epoch.boundary(
            runner.session, runner.sent, event["cancel"], call.blocks, call.muted_at
        )

    def result(worker):
        signal = trial.signal
        if worker is not call or not signal or signal.session is not runner.session:
            raise RuntimeError("Missing or unrelated cut")
        return dict(
            armed=trial.apply,
            eligible=signal.eligible,
            applied=trial.applied,
            empty=trial.empty,
            repair_ms=trial.cost,
            position=signal.edge.position // FS,
            heard=signal.heard,
            epoch=signal.epoch,
        )

    call.send_json = capture
    call.score_wire = result


class Trial(paced.Four):
    def prepare(self, b):
        original = super().prepare(b)
        if not original["base7"][0] == "stream7" or paced.pace.RATE != 24000:
            raise ValueError("Expected original 16+7 and 24 kHz sink")
        factory = partial(paced.Refresh, graph=self.graph, owner=self.owner)
        instance = partial(CutBank, factory=factory, control=self)
        return {mode: ("stream7", instance) for mode in ("base7", "recode7")}

    def tune(self, name, runner):
        if name not in ("base7", "recode7"):
            raise ValueError("Wrong comparison")
        super().tune("base7", runner)
        self.trial = SimpleNamespace(
            apply=name == "recode7", signal=None, applied=False, cost=0.0, empty=False
        )
        attach(runner, self.trial)


def main():
    t = Trial()
    paced.pace.main(extra=("base7", "recode7"), prepare=t.prepare, tune=t.tune, steps=4)
    if t.ready is None:
        raise RuntimeError("No active trials")
    thermal.verify(t.ready, thermal.sample())


if __name__ == "__main__":
    main()
