"""Reframe four existing video codes at tick 8 or 24 of a silent block.

Use the real committed silent slices and their original audio codes. The
next solver starts on a full window. Never reinterpret the old query
positions, borrow a future KV bank or recycle the random samples that
produced already visible pictures.
"""

from dataclasses import dataclass, replace
from unittest.mock import patch

import numpy as np

HERE = (8, 24)


def splice(previous, present, tick):
    """Take the last four complete codes and their 32 audio features."""
    import torch

    if tick not in HERE:
        raise ValueError("Only the two interiors of an idle pair")
    result = []
    for x, y, n in zip(previous, present, (4, 32), strict=True):
        if (
            x.shape != y.shape
            or x.shape[2] != n
            or x.device != y.device
            or x.dtype != y.dtype
        ):
            raise ValueError("Malformed history")
        split = n * tick // 32
        result.append(torch.cat((x[:, :, split:], y[:, :, :split]), dim=2))
    return tuple(result)


@dataclass(frozen=True)
class Alternative:
    start: object
    end: object
    tick: int
    feature: object

    def make(self, edge, fs):
        a, b = self.start, self.end
        if not (
            a.session is b.session
            and not len(a.pcm)
            and not len(b.pcm)
            and a.position >= 57 * fs
            and b.position - a.position == 32 * fs
            and b.state[1] == a.state[1] + 1
            and len(a.state[3]) == len(b.state[3]) == 32 * fs
            and not np.any(a.state[3])
            and not np.any(b.state[3])
            and a.position + self.tick * fs == edge.position
            and edge.origin == edge.position
            and edge.fallback.position == edge.position + 8 * fs
            and b.kv is None
            and b.cache is None
            and b.latents is None
            and not b.prepared_profile
            and b.decoder_draft is None
            and self.feature is not None
        ):
            raise ValueError("Not an all-quiet block with a closed history")
        # All 32 ticks of PCM in state[3] are digital zero.
        # The sink, post-draw generator state, and silent cue belong to this
        # exact full idle evaluation. No samples of a future reply are used.
        state = list(b.state)
        state[0] = edge.position
        state[5] = splice(a.state[5], b.state[5], self.tick)
        return replace(b, state=tuple(state), decoder_context=self.feature)


class Remember:
    """Render ordinary packets until an idle edge becomes eligible once."""

    def __init__(self, create, b, session, look):
        if look != 7:
            raise ValueError("Only the complete 16+7 condition")
        self.session = session
        self.bank = create(b, session, look)
        self.choices = {}
        self.spoke = False

    def render(self, a, req):
        import torch

        with torch.inference_mode():
            return self._render(a, req)

    def _render(self, a, req):
        from .rebase import FS, Cursor

        if req.session is not self.session or req.parent not in req.retain:
            raise ValueError("Expired call or branch")
        bank = self.bank
        # Fill only the requested interior. The previous end remains
        # available until the replacement actually wins the send race.
        for e in req.retain:
            if isinstance(e, Cursor) and e.fallback is not None and e not in bank.saved:
                if e.fallback not in self.choices or e.fallback not in bank.saved:
                    raise ValueError("No matching idle history")
                bank.saved[e] = self.choices[e.fallback].make(e, FS)
        self.spoke |= a.response_id != "idle"
        self.choices = {
            e: c for e, c in self.choices.items() if e in req.retain and not self.spoke
        }
        if self.spoke or a.sample_start < 57 * FS or len(req.children) != 2:
            return bank.render(a, req)
        if np.any(a.pcm) or np.any(a.lookahead) or not req.listening_cues:
            raise ValueError(
                "A silent split needs quiet PCM, lookahead and listening cues"
            )
        before = bank.saved[req.parent]
        # Same features used to smooth the following decode, sampled at
        # the interior as well as the original end. No second VAE call.
        hold = {}
        keep = bank.renderer.keep_context

        def capture(features, t):
            if t not in (16, 32) or t - 8 in hold:
                raise ValueError("Unexpected decoder extent")
            hold[t - 8] = keep(features, t - 8)
            return keep(features, t)

        with patch.object(bank.renderer, "keep_context", capture):
            packets = bank.render(a, req)
        if set(hold) != set(HERE):
            raise ValueError("Silent decoder did not expose both boundaries")
        end = bank.saved[req.children[-1]]
        for key, t in zip(req.children, HERE, strict=True):
            self.choices[key] = Alternative(before, end, t, hold[t])
        return packets
