"""Keep a 64-frame H.264 group across the private 8-tick quiet boundary.

The encoder is a single-owner, linear resource. A retracted packet can
have consumed the encoder. Before emitting a dependent picture on a new
branch, reconstruct and verify *only* the already published prefix. No
prior frame of a rejected branch is admitted as a prediction reference.
"""

from dataclasses import dataclass

from video_codec import _h264, _packet, dimensions

SPAN = 64


@dataclass
class Group:
    end: int
    size: tuple
    committed: tuple
    encoder: object | None


def resume(previous, tick, size):
    if previous is None:
        return _h264(size=size), (), 0
    if previous.end != tick or previous.size != size:
        raise ValueError("Cannot continue another H.264 timeline")
    chunks = previous.committed
    used = sum(len(frames) for frames, _ in chunks)
    if not 0 < used < SPAN or used % 8:
        raise ValueError("Invalid packet group")
    codec, previous.encoder = previous.encoder, None
    if codec is None:
        codec = _h264(size=size)
        pts = 0
        for frames, expected in chunks:
            if _packet(codec, frames, pts) != expected:
                # Fail closed to an independent group, even for one byte.
                return _h264(size=size), (), 0
            pts += len(frames)
    return codec, chunks, used


def packet(frames, tick, previous):
    if len(frames) not in (8, 16) or tick < 0:
        raise ValueError("Require 8 or 16 contiguous pictures")
    size = dimensions(frames)
    codec, entries, used = resume(previous, tick, size)
    # Starting a response eight ticks earlier must not move the ordinary
    # keyframe away from its original deadline. Split the *video bytes*
    # internally if needed. This remains one timed packet with its own PCM.
    n = min(len(frames), SPAN - used)
    part = _packet(codec, frames[:n], used)
    here = tick + n
    if used + n == SPAN:
        state = None
    else:
        # These frames belong to the bounded replay, never a reusable
        # pool. Keep a read-only view to allow a verified retry.
        head = frames[:n].view()
        head.setflags(write=False)
        state = Group(here, size, (*entries, (head, part)), codec)
    if n == len(frames):
        return part, state
    suffix, state = packet(frames[n:], here, state)
    return part + suffix, state
