"""Shorten the stale interval after an interruption without redoing the prefix.

This is a speculative branch in the private renderer. The prefix was conditioned
on speech across a longer interval. Cropping those K/V rows does not remove
that influence. Commit the repair only if its *entire* parent remains valid.
"""

from argparse import Namespace
from contextlib import contextmanager
from dataclasses import dataclass

import fixed as f
import numpy as np
import torch
from research.chertavatar.phase2.windows import Checkpoint

from phase3.engine import Renderer
from phase3.graphs import streaming

FS = f.FS


def suffix_engine(b, args):
    """Only the two alternate suffixes are reachable after capture.

    The replay uses normal live text conditioning here to avoid a second
    three-prompt bank. All layers share the same weights as the 16-tick path.
    """
    options = Namespace(**vars(args))
    options.freeze_text = options.swap_cues = options.normalized_text = False
    options.cue_cache = False
    engine = streaming(options)
    engine.window = 8
    engine.prime(b)
    del engine.branches[0], engine.branches[2]
    return engine


@dataclass(frozen=True)
class Tail:
    parent: Checkpoint
    child: Checkpoint
    features: torch.Tensor
    last: dict | None

    def splice(self):
        """Collect the projected rows in absolute order at each sigma."""
        p, q = self.parent, self.child
        first = not len(p.pcm)
        if (
            p.session is not q.session
            or p.position + 16 * FS != q.position
            or first == (self.last is not None)
        ):
            raise ValueError("Mismatched speech branch")
        if first:
            if len(q.pcm) != 16 * FS or not q.kv:
                raise ValueError("No live midpoint")
            return {
                k: tuple(v[:, : v.shape[1] // 2] for v in pair)
                for k, pair in q.kv.items()
            }
        if len(p.pcm) != 16 * FS or not p.kv or p.kv.keys() != self.last.keys():
            raise ValueError("Missing suffix projection")
        return {
            k: tuple(
                torch.cat((v, w), 1) for v, w in zip(pair, self.last[k], strict=True)
            )
            for k, pair in p.kv.items()
        }

    def branch(self):
        p, q = self.parent, self.child
        first = not len(p.pcm)
        kv = self.splice()
        # After a full block the sampler has advanced the RNG and audio
        # window. Rewind both to the native entry, keeping only the cue.
        end = 8 if first else 24
        source = q.latents if first else q.state[5]
        audio = q.pcm if first else q.state[3]
        if len(audio) != (end + 8) * FS or source is None:
            raise ValueError("Unexpected chunk state")
        if not first and not np.array_equal(audio[: 16 * FS], p.pcm):
            raise ValueError("Changed committed waveform")
        latent = tuple(
            x[:, :, :n] for x, n in zip(source, (end // 8, end), strict=True)
        )
        return Checkpoint(
            p.session,
            (*p.state[:-1], q.state[-1]),
            audio[: end * FS].copy(),
            q.cache if first else p.cache,
            kv,
            latent,
            decoder_context=self.features,
        )


class Intercept(Renderer):
    """Keep the normalized interface to a 16-tick sender. Issuance stays separate."""

    @contextmanager
    def attention(self, b, prior, size, saved, stop):
        with super().attention(b, prior, size, saved, stop):
            yield
        if len(prior.pcm):
            self.last = saved

    def keep_context(self, features, t):
        if t == 16:
            self.intermediate = super().keep_context(features, 8)
        return super().keep_context(features, t)

    def hold(self, samples, stop=None):
        if (
            not getattr(self.engine, "save_eight", False)
            or self.step != 16
            or not np.any(samples[: 16 * FS])
        ):
            raise ValueError("Use a qualified speaking branch")
        self.last = self.intermediate = None
        parent = self.cursor
        try:
            pictures = self.render(samples, 2, None, stop=stop)
            if self.intermediate is None:
                raise ValueError("Expected decoder context")
            return pictures, Tail(parent, self.cursor, self.intermediate, self.last)
        finally:
            self.last = self.intermediate = None

    def repair(self, tail, engine, stop=None):
        """Return a complete new branch without changing the owner's cursor."""
        return self.replace_suffix(
            tail, engine, Renderer, np.zeros(15 * FS, np.int16), None, stop
        )

    def replace_suffix(self, tail, engine, create, payload, profile, stop=None):
        """Shared rollback path for a repair and controls using the original audio."""
        if (
            tail.parent.session is not self.session
            or engine.window != 8
            or engine.model is not self.engine.model
            or self.reference is not self.b.reference
        ):
            raise ValueError("Incompatible renderer or stale branch")
        saved = self.cursor
        try:
            q = create(
                self.b,
                engine=engine,
                gain=1.0,
                fade=5,
                appearance=self.appearance,
                exposure=self.exposure,
                quarter_fill="qLast",
            )
            q.session = self.session
            q.restore(tail.branch())
            replacement = q.render(payload, 3, profile, stop=stop)
            if q.cursor.position != tail.child.position:
                raise ValueError("Changed time axis")
            return replacement, q.cursor
        finally:
            self.restore(saved)
