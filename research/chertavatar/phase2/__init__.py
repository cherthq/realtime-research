"""Offline and opt-in playground experiments with interruptible output."""

# Spoken packets keep one immutable 16-tick prefix. Seven is the native
# lookahead. Less context is an explicit ablation, never a new global default.
WINDOWS = {"stream7": 7, "paired7": 7, "stream3": 3, "stream0": 0}


class RenderAborted(Exception):
    """A cancelled branch unwound without producing a new checkpoint."""
