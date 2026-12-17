"""Renderer-side checkpoint bank. One owner per research call, no global queue."""

import time
from dataclasses import replace
from unittest.mock import patch

import fixed as f
import numpy as np
import torch
from realtime.streaming import GeneratedBatch

from . import RenderAborted
from .stream import FIRST, FS, MAX_PENDING, STEP
from .windows import WindowRenderer


class SessionBank:
    def __init__(self, b, session, look, *, factory=WindowRenderer):
        self.session = session
        self.b = b
        self.look = look
        self.saved = {}
        self.renderer = None
        self.factory = factory

    @torch.inference_mode()
    def render(self, audio, request):
        b = self.b
        start = time.monotonic()
        parent = request.parent
        children = request.children
        if (
            request.session is not self.session
            or parent.position != audio.sample_start
            or parent not in request.retain
            or len(request.retain) > MAX_PENDING + 1
        ):
            raise ValueError("Invalid or stale branch")
        pair = len(children) == 2
        if request.stop is not None and request.stop.is_set():
            raise RenderAborted
        if pair and (audio.response_id != "idle" or parent.position == 0):
            raise ValueError("Pairing is for speculative listening only")
        if parent.position == 0:
            if self.renderer is not None or len(audio.pcm) != FIRST * FS:
                raise ValueError("Bad initial cursor")
            b.seed = 12029
            b.reset()
            cue = b.listening.preview(audio)
            if not request.listening_cues:
                cue = replace(cue, profile="speaking")
            with patch.object(b.listening, "preview", lambda _: cue):
                values = [(audio, f.gen(b, audio).frames)]
            self.renderer = self.factory(b, STEP, self.look)
        else:
            # Never restore by timestamp alone. A missed replacement may have
            # a different state at precisely the same media timestamp.
            self.saved = {edge: self.saved[edge] for edge in request.retain}
            self.renderer.restore(self.saved[parent])
            observed = np.concatenate([audio.pcm, audio.lookahead])
            result = self.renderer.render(
                observed,
                audio.epoch,
                None if request.listening_cues else "speaking",
                idle_pair=pair,
                stop=request.stop,
            )
            if pair:
                front, back, end_state = result
                self.saved[children[1]] = end_state
                other = replace(audio, sample_start=children[0].position)
                values = [(audio, front), (other, back)]
            else:
                values = [(audio, result)]
        self.saved[children[0]] = self.renderer.cursor
        for edge in children:
            if edge.position != self.saved[edge].position:
                raise RuntimeError("Snapshot alignment failure")
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        return tuple(GeneratedBatch(a, y, elapsed) for a, y in values)
