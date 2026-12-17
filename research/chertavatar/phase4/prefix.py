"""Share a finite, silent opening on a frozen single-owner portrait.

There is no insert operation on the reusable table. All of it is built
before any caller exists, with synthetic zero audio. A request has to be
the next edge on that exact path. A call cannot opt back in after leaving.
"""

import time
from dataclasses import dataclass, replace

import fixed as f
import numpy as np
import torch
from realtime.contracts import AudioChunk
from research.chertavatar.phase2 import RenderAborted
from research.chertavatar.phase2.stream import (
    FIRST,
    FS,
    MAX_PENDING,
    STEP,
    Edge,
    Request,
)

from phase3.runtime import MODES, factory

from .encoded import Cached, Writer

PAIRS = 5
BOOT = FIRST * FS
HALF = STEP * FS


@dataclass(frozen=True)
class Bundle:
    pixels: tuple
    poses: tuple
    codes: tuple


def quiet(requester, parent, order):
    """Construct input for the private priming pass, independent of any caller."""
    pair = parent.position != 0
    n = HALF if pair else BOOT
    children = tuple(
        Edge(order + i, parent.position + n * (i + 1)) for i in range(1 + int(pair))
    )
    return (
        AudioChunk(
            "idle",
            0,
            parent.position,
            np.zeros(n, np.int16),
            n,
            np.zeros(7 * FS, np.int16),
        ),
        Request(requester, parent, children, (parent,), listening_cues=True),
    )


def eligible(a, req):
    pair = a.sample_start != 0
    length = HALF if pair else BOOT
    if pair and (a.sample_start < BOOT or (a.sample_start - BOOT) % (2 * HALF)):
        return False
    return bool(
        req.listening_cues
        and a.epoch == 0
        and a.response_id == "idle"
        and a.valid_samples == len(a.pcm) == length
        and len(a.lookahead) == 7 * FS
        and not np.any(a.pcm)
        and not np.any(a.lookahead)
        and len(req.children) == 1 + int(pair)
        and all(
            c.position == a.sample_start + (j + 1) * length
            for j, c in enumerate(req.children)
        )
    )


class Opening:
    """Process-local only. Invalidate with the backend, its reference or prompts."""

    @torch.inference_mode()
    def __init__(self, b, engine, portrait, pairs=PAIRS, *, hot=True):
        if not 1 <= pairs <= PAIRS or b.seed != 12029 or b.reference is None:
            raise ValueError("Use the fixed seed and a loaded test portrait")
        self.source = b
        self.engine = engine
        self.portrait = portrait
        self.factory = factory(b, engine, MODES["joint7"], portrait=portrait)
        self.reference = b.reference
        self.prompts = tuple(sorted((k, *v) for k, v in b.prompt_contexts.items()))
        self.schedule = b.sigmas
        self.version = self.stamp()
        self.data = {}
        self.prime_ms = []
        writer = Writer()
        session = object()
        bank = self.factory(b, session, 7)
        parent = Edge(0, 0)
        for i in range(1 + pairs):
            a, req = quiet(session, parent, 2 * i + 1)
            (out, ms) = f.timed(bank.render, a, req)
            states = []
            for child, r in zip(req.children, out, strict=True):
                if np.any(r.audio.pcm) or np.any(r.audio.lookahead):
                    raise ValueError("Non-silent input in opening")
                # Unowned templates here only. Never convert a live user's
                # state into a template. The middle cache is immutable.
                p = bank.saved[child]
                if p.position != child.position or np.any(p.pcm) or np.any(p.state[3]):
                    raise ValueError("Invalid silent cursor")
                states.append(
                    replace(p, session=None) if hot or not len(p.pcm) else None
                )
                r.frames.flags.writeable = False
            self.data[parent.position] = Bundle(
                tuple(v.frames for v in out),
                tuple(states),
                tuple(writer.add(v) for v in out),
            )
            self.prime_ms.append(ms)
            parent = req.children[-1]
        self.appearance = bank.renderer.appearance
        self.exposure = bank.renderer.exposure
        self.end = parent.position
        self.wire_bytes = sum(
            len(cast.payload) + cast.last.nbytes
            for item in self.data.values()
            for cast in item.codes
        )
        self.host_bytes = sum(
            x.nbytes for entry in self.data.values() for x in entry.pixels
        )
        self.validate(b, 7)

    def stamp(self):
        b = self.source
        return (
            id(b.modules.transformer.velocity_model),
            id(b.reference),
            id(b.sigmas),
            b.listening.profile,
            b.warm_profile,
            b.seed,
            tuple(
                (k, *(id(t) for t in v)) for k, v in sorted(b.prompt_contexts.items())
            ),
        )

    def validate(self, b, look):
        if (
            look != 7
            or b is not self.source
            or self.stamp() != self.version
            or b.modules.transformer.velocity_model is not self.engine.model
        ):
            raise ValueError("Opening does not belong to this model and portrait")

    def bind(self, b, session, look, *, compact=False, lazy=False):
        self.validate(b, look)
        if not compact and any(p is None for v in self.data.values() for p in v.poses):
            raise ValueError("Missing hot midpoints")
        return Reader(self, self.factory(b, session, look), compact, lazy=lazy)


@dataclass(frozen=True)
class Deferred:
    parent: object
    expected: object


class Reader:
    """A per-call, revocable cursor with private edges and buffer accounting."""

    def __init__(self, opening, base, compact, *, lazy=False):
        if lazy and (compact or not getattr(opening, "sealed", False)):
            raise ValueError("Lazy lookup requires sealed backing and real checkpoints")
        self.lazy = lazy
        self.handle = object()
        self.library = opening
        self.base = base
        self.compact = compact
        self.session = base.session
        self.tip = Edge(0, 0)
        self.hits = 0
        self.rebuilds = 0

    def materialize(self):
        b = self.base
        b.b.reset()
        f.put(b.b, self.library.data[0].poses[0].state)
        b.renderer = b.factory(b.b, STEP, 7)
        b.renderer.appearance = self.library.appearance
        b.renderer.exposure = self.library.exposure
        # The graph remains authoritative at the first non-cached request.
        # The ledger has been private to this reader up to this point.
        for edge, state in b.saved.items():
            if state.session is not self.handle:
                raise ValueError("Foreign deferred cursor")
            b.saved[edge] = replace(state, session=b.renderer.session)

    def ensure(self, edge):
        value = self.base.saved[edge]
        if not isinstance(value, Deferred):
            if hasattr(value.cache, "unpack"):
                cache, kv = value.cache.unpack(self.library.engine, value.kv)
                self.base.saved[edge] = replace(value, cache=cache, kv=kv)
            return
        r = self.base.renderer
        r.restore(value.parent)
        quiet = np.zeros(23 * FS, np.int16)
        first, last, _ = r.render(quiet, 0, None, idle_pair=True)
        if (
            r.cursor.position != edge.position
            or not np.array_equal(first, value.expected[0])
            or not np.array_equal(last, value.expected[1])
        ):
            raise ValueError("Reconstructed midpoint diverged")
        self.base.saved[edge] = r.cursor
        self.rebuilds += 1

    @torch.inference_mode()
    def render(self, a, req):
        start = time.monotonic()
        b = self.base
        if (
            req.session is not self.session
            or req.parent not in req.retain
            or req.parent.position != a.sample_start
            or len(req.retain) > MAX_PENDING + 1
            or len(set(req.retain)) != len(req.retain)
        ):
            raise ValueError("Mismatched request")
        self.library.validate(b.b, b.look)
        if req.stop is not None and req.stop.is_set():
            raise RenderAborted
        slot = self.library.data.get(a.sample_start)
        if self.tip != req.parent or slot is None or not eligible(a, req):
            self.tip = None
            if a.sample_start:
                if self.lazy and b.renderer is None:
                    if req.parent not in b.saved:
                        raise ValueError("Missing deferred parent")
                    self.materialize()
                self.ensure(req.parent)
            return b.render(a, req)
        if not a.sample_start:
            if b.renderer is not None or self.hits or len(req.retain) != 1:
                raise ValueError("Repeated startup or invalid retention")
            if not self.lazy:
                self.materialize()
        else:
            if req.parent not in b.saved or isinstance(b.saved[req.parent], Deferred):
                raise ValueError("Missing opening parent")
            b.saved = {k: b.saved[k] for k in req.retain}
        renderer = b.renderer
        outputs = []
        for i, (child, state, frames) in enumerate(
            zip(req.children, slot.poses, slot.pixels, strict=True)
        ):
            if len(slot.poses) == 2 and not i and self.compact:
                value = Deferred(b.saved[req.parent], slot.pixels)
            else:
                if state.session is not None or state.position != child.position:
                    raise ValueError("Incompatible opening state")
                owner = self.handle if self.lazy else renderer.session
                value = replace(state, session=owner)
            b.saved[child] = value
            # Send the sealed array only to the read-only codec. Epoch,
            # response accounting and the sampling cursor are always private.
            outputs.append(
                (
                    a if not i else replace(a, sample_start=req.children[0].position),
                    frames.view() if self.lazy else frames.copy(),
                )
            )
        self.tip = req.children[-1]
        if not self.lazy:
            renderer.restore(b.saved[self.tip])
            torch.cuda.synchronize()
        self.hits += 1
        elapsed = time.monotonic() - start
        return tuple(
            Cached(audio, x, elapsed, self.session, code)
            for (audio, x), code in zip(outputs, slot.codes, strict=True)
        )
