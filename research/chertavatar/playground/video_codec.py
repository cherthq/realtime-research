"""Byte-framed video packets for the private playground."""

import io
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from PIL import Image


def _h264():
    import av

    codec = av.CodecContext.create("libx264", "w")
    codec.width, codec.height, codec.pix_fmt = 512, 384, "yuv420p"
    codec.time_base = Fraction(1, 25)
    codec.thread_count = 4
    codec.options = {
        "preset": "veryfast",
        "tune": "zerolatency",
        "crf": "20",
        "profile": "baseline",
        "level": "3.0",
    }
    return codec


def _packet(codec, frames, start=0):
    import av

    packet = io.BytesIO()
    for i, frame in enumerate(frames, start):
        image = av.VideoFrame.from_ndarray(frame, format="rgb24")
        image.pts = i
        (chunk,) = codec.encode(image)
        packet.write(chunk.size.to_bytes(4, "big"))
        packet.write(bytes(chunk))
    return packet.getvalue()


def encode(frames, h264):
    """One independently decodable block for streaming over the private tunnel."""
    if h264:
        return _packet(_h264(), frames)
    packet = io.BytesIO()
    for frame in frames:
        image = io.BytesIO()
        Image.fromarray(frame).save(image, "JPEG", quality=78)
        packet.write(image.tell().to_bytes(4, "big"))
        packet.write(image.getbuffer())
    return packet.getvalue()


@dataclass
class VideoPrefix:
    """Exactly one committed prefix. The single publisher owns this object."""

    end: int
    frames: np.ndarray
    sent: bytes
    encoder: object | None


def encode_pair(frames, tick, previous):
    """Emit immediately but keep the same H.264 group for the next 16 frames.

    Only the continuous decoder in the VM movie accepts dependent suffixes.
    The publisher may abandon an encoded suffix and retry the same position.
    Never reuse references from a discarded branch.
    """
    if len(frames) != 16:
        raise ValueError("The paired encoder needs a full sixteen-frame segment")
    if previous is None:
        codec = _h264()
        front = _packet(codec, frames)
        return front, VideoPrefix(tick + len(frames), frames, front, codec)
    if tick != previous.end:
        raise ValueError("Video prefix is on another timeline")
    codec, previous.encoder = previous.encoder, None
    if codec is None:
        # Another branch consumed the encoder. Rebuild from committed RGB,
        # then verify the original bitstream before sending dependent frames.
        codec = _h264()
        if _packet(codec, previous.frames) != previous.sent:
            # A standalone keyframe remains safe if x264 was nondeterministic.
            return encode(frames, True), None
    return _packet(codec, frames, 16), None
