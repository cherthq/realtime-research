"""Byte-framed video packets for the private playground."""

import io
import time
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from PIL import Image


def dimensions(frames):
    if not len(frames):
        raise ValueError("Cannot encode an empty packet")
    h, w = frames[0].shape[:2]
    if any(frame.shape != (h, w, 3) or frame.dtype != np.uint8 for frame in frames):
        raise ValueError("Packet requires uniform RGB8 frames")
    return w, h


def _h264(*, size):
    import av

    if size not in ((512, 384), (640, 480)):
        raise ValueError("Unsupported video geometry")
    codec = av.CodecContext.create("libx264", "w")
    codec.width, codec.height = size
    codec.pix_fmt = "yuv420p"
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
        return _packet(_h264(size=dimensions(frames)), frames)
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
        codec = _h264(size=dimensions(frames))
        front = _packet(codec, frames)
        return front, VideoPrefix(tick + len(frames), frames, front, codec)
    if dimensions(frames) != dimensions(previous.frames):
        raise ValueError("Different video geometry within a group")
    if tick != previous.end:
        raise ValueError("Video prefix is on another timeline")
    codec, previous.encoder = previous.encoder, None
    if codec is None:
        # Another branch consumed the encoder. Rebuild from committed RGB,
        # then verify the original bitstream before sending dependent frames.
        codec = _h264(size=dimensions(frames))
        if _packet(codec, previous.frames) != previous.sent:
            # A standalone keyframe remains safe if x264 was nondeterministic.
            return encode(frames, True), None
    return _packet(codec, frames, 16), None


def encode_live(item, previous, h264, mode, *, sequence=None):
    import json

    from protocol import signals
    from realtime.contracts import FRAME_SAMPLES as FS
    from research.chertavatar.phase2 import WINDOWS
    from research.chertavatar.phase2.audio import downsample, packet_pcm

    cpu = time.monotonic()
    batch = item.batch
    audio = batch.audio
    prefix = None
    if mode == "paired7" and sequence is None:
        sequence = encode_pair
    if sequence is not None:
        if not h264 or mode not in WINDOWS:
            raise ValueError("Dependent frames require the H.264 window receiver")
        if previous is not None:
            previous, prefix = previous
    tail = None
    if mode in WINDOWS and previous is not None:
        previous, tail = previous
    metrics, pixels = signals(batch.frames, audio.pcm, previous)
    wave = b""
    if mode in WINDOWS:
        wave, tail = packet_pcm(audio, tail) if item.speech_samples else (b"", None)
        pixels = (pixels, tail)
    elif item.speech_samples:
        wave = downsample(audio.pcm).tobytes()
    meta = {
        **metrics,
        "frames": len(batch.frames),
        "mode": mode,
        "ms": round(batch.compute_seconds * 1000, 1),
        "epoch": audio.epoch,
        "start": audio.sample_start // FS,
        "response": item.response_start,
        "speechSamples": item.speech_samples,
        "speechOffset": getattr(item, "speech_offset", 0),
        "audioSize": len(wave),
    }
    if sequence is not None and audio.sample_start:
        data, prefix = sequence(batch.frames, audio.sample_start // FS, prefix)
    else:
        data = encode(batch.frames, h264)
    if sequence is not None:
        pixels = (pixels, prefix)
    if hasattr(batch, "render_started"):
        meta["cpuLagMs"] = round(1000 * (cpu - batch.render_started), 3)
        meta["cpuMs"] = round(1000 * (time.monotonic() - cpu), 3)
    header = json.dumps(meta, allow_nan=False).encode()
    return len(header).to_bytes(4, "big") + header + wave + data, pixels
