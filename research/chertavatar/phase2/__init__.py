"""Offline and opt-in playground experiments with interruptible output."""

# Spoken packets keep one immutable 16-tick prefix. Seven is the native
# lookahead. Less context is an explicit ablation, never a new global default.
WINDOWS = {"stream7": 7, "paired7": 7, "stream3": 3, "stream0": 0}


def video_block_tokens(width, height):
    """Each 32-tick block has four temporal slots on a stride-32 grid."""
    if width <= 0 or height <= 0 or width % 32 or height % 32:
        raise ValueError("Expected whole spatial video tokens")
    return 4 * (width // 32) * (height // 32)


class RenderAborted(Exception):
    """A cancelled branch unwound without producing a new checkpoint."""
