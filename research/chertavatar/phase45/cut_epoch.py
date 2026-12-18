"""Identify the last mutable acoustic state from *published* 24 kHz samples."""

from dataclasses import dataclass

import numpy as np

from .sequence import FS

FRAME = FS // 2
HALF = 16 * FS


@dataclass(frozen=True)
class Stop:
    session: object
    edge: object
    epoch: int
    heard: int
    eligible: bool

    def matches(self, session, edge, epoch):
        return (
            self.eligible
            and session is self.session
            and edge == self.edge
            and epoch == self.epoch
        )


def boundary(session, edge, epoch, blocks, muted):
    """Require a speech block right on the published edge. Keep all other cuts."""
    if not blocks or muted is None or muted < 0:
        raise ValueError("No mute on this receiver")
    b = blocks[-1]
    n = len(b["motion"])
    if (b["start"] + n) * FS != edge.position or n not in (16, 25):
        raise ValueError("Different delivered edge")
    since = muted - b["at"]
    if since < 0:
        return Stop(session, edge, epoch, 0, False)
    heard = min(since * 2, n * FS)
    ok = (
        n == 16
        and (edge.position - 25 * FS) % (2 * HALF) == 0
        and b["speechSamples"] > 0
        and heard < HALF
    )
    return Stop(session, edge, epoch, heard, ok)


def tail(pcm, heard):
    """Create a 39-tick encoder input. Explicitly discard all seven support ticks."""
    if pcm.shape != (2 * HALF,) or pcm.dtype != np.int16 or not 0 <= heard < HALF:
        raise ValueError("Invalid history")
    q = HALF + heard
    moved = np.zeros(39 * FS, np.int16)
    moved[:q] = pcm[:q]
    return moved


def update(source, heard, project):
    """Replace the latest 16-code archive once, preserving the previous half."""
    before = source[3]
    clean = tail(before, heard)
    v, original = source[5]
    code = project(clean)
    if code.shape != original[:, :, 16:].shape or original.shape[2] != 32:
        raise ValueError("Re-encode has wrong length")
    a = original.clone()
    a[:, :, 16:].copy_(code)
    cut = HALF + heard
    if not (
        a[:, :, :16].equal(original[:, :, :16])
        and a[:, :, 16:].equal(code)
        and np.array_equal(before[:cut], clean[:cut])
        and not np.any(clean[cut:])
    ):
        raise ValueError("History ownership failure")
    return (*source[:3], clean[: 2 * HALF].copy(), source[4], (v, a), source[6])
