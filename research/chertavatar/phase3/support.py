"""Backwards temporal dependencies of the released LTX unpatch decoder."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Crop:
    # The layer consumes a cropped tensor. Indices of its result are relative
    # to that tensor, except for true left and right video boundaries.
    before: int
    after: int
    keep: slice


def support(count, layers, start, end):
    """Return the input interval and one output crop per symmetric operation.

    A temporal upsampler of stride s runs its convolution first, expands each
    sample and drops s-1 leading samples. Output j needs centre ceil(j/s).
    A residual block with two radius-one convolutions needs radius two.
    """
    if count < 1 or any(r < 0 or s not in (1, 2) for r, s in layers):
        raise ValueError("Unsupported temporal operation")
    sizes = [count]
    for _, stride in layers:
        sizes.append((sizes[-1] - 1) * stride + 1)
    if not 0 <= start < end <= sizes[-1]:
        raise ValueError("Empty or out-of-range decode")
    reverse = []
    for (radius, stride), size in zip(
        reversed(layers), reversed(sizes[:-1]), strict=True
    ):
        lo = max(0, (start + stride - 1) // stride - radius)
        hi = min(size, (end - 1 + stride - 1) // stride + 1 + radius)
        length = (hi - lo - 1) * stride + 1
        keep = slice(start - lo * stride, end - lo * stride)
        if not 0 <= keep.start < keep.stop <= length:
            raise ValueError("The decoder cannot supply this slice")
        reverse.append(Crop(hi - lo, length, keep))
        start, end = lo, hi
    return slice(start, end), tuple(reversed(reverse))


def segment(width, prefix, tokens):
    """Select a graph by committed *video* length, never by call order."""
    if width not in (8, 16, 32) or tokens <= 0 or tokens % 4:
        raise ValueError("Invalid streaming geometry")
    block = tokens * width // 32
    if prefix < 0 or prefix >= tokens or prefix % block:
        raise ValueError("Incomplete or out-of-window prefix")
    return prefix // block
