"""Opt-in paired PCM/RGB handoff to the local standard CLI publisher.

The capability is ephemeral and call-scoped. Never expose the listener or token
to the browser. ACK means local publication, not native FaceTime/phone playback.
"""

import asyncio
import json
import struct
import time
from collections import deque


def encode_packet(header, payload=b""):
    raw = json.dumps(header, separators=(",", ":")).encode()
    size = 4 + len(raw) + len(payload)
    if len(raw) > 2048 or size > 640 * 1024:
        raise ValueError("Oversized paired packet")
    return struct.pack("!II", size, len(raw)) + raw + payload


async def read_packet(reader):
    (size,) = struct.unpack("!I", await reader.readexactly(4))
    if not 6 <= size <= 4096:
        raise ValueError("Invalid handoff acknowledgement length")
    raw = await reader.readexactly(size)
    (length,) = struct.unpack("!I", raw[:4])
    if length != size - 4:
        raise ValueError("Unexpected acknowledgement payload")
    result = json.loads(raw[4:])
    if not isinstance(result, dict) or result.get("v") != 1:
        raise ValueError("Invalid handoff acknowledgement")
    return result


class PairWriter:
    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer
        self.seq = 0
        self.pending = {}
        self.lock = asyncio.Lock()
        self.closed = False
        self.task = asyncio.create_task(self._receive())

    @classmethod
    async def connect(cls, port, token):
        if not isinstance(port, int) or not 1024 <= port <= 65535:
            raise ValueError("Invalid local handoff port")
        if len(token) != 64 or any(c not in "0123456789abcdef" for c in token):
            raise ValueError("Invalid handoff capability")
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection("127.0.0.1", port), 3
        )
        try:
            writer.write(encode_packet(dict(v=1, type="hello", token=token)))
            await writer.drain()
            if await asyncio.wait_for(read_packet(reader), 3) != dict(
                v=1, type="ready"
            ):
                raise ValueError("Handoff not ready")
        except BaseException:
            writer.close()
            await writer.wait_closed()
            raise
        return cls(reader, writer)

    async def _receive(self):
        try:
            while not self.closed:
                message = await read_packet(self.reader)
                kind = message.get("type")
                key = (
                    kind,
                    message.get("seq") if kind == "ack" else message.get("epoch"),
                )
                pending = self.pending.get(key)
                if pending is None:
                    raise ValueError("Unexpected handoff acknowledgement")
                if not pending.done():
                    pending.set_result(message)
        except (Exception, asyncio.CancelledError):
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(ConnectionError("Paired handoff ended"))
            if not self.closed:
                self.closed = True
                self.writer.close()

    async def _send(self, header, payload, key):
        if self.closed or len(self.pending) >= 3 or key in self.pending:
            raise ConnectionError("Paired handoff unavailable or overloaded")
        future = asyncio.get_running_loop().create_future()
        self.pending[key] = future
        try:
            async with self.lock:
                self.writer.write(encode_packet(header, payload))
                await self.writer.drain()
            return await asyncio.wait_for(future, 2)
        except BaseException:
            # A timed-out/cancelled native write has an uncertain outcome. End
            # this stream so it cannot later publish behind a replacement call.
            self.closed = True
            self.writer.close()
            raise
        finally:
            self.pending.pop(key, None)

    async def pair(self, rgb, pcm, epoch, position, speaking):
        seq = self.seq
        self.seq += 1
        return await self._send(
            dict(
                v=1,
                type="pair",
                seq=seq,
                epoch=epoch,
                position=position,
                speaking=bool(speaking),
                width=512,
                height=384,
                samples=1920,
            ),
            pcm.astype("<i2", copy=False).tobytes() + rgb,
            ("ack", seq),
        )

    async def cancel(self, epoch):
        return await self._send(
            dict(v=1, type="cancel", epoch=epoch), b"", ("cancel_ack", epoch)
        )

    async def close(self):
        self.closed = True
        self.writer.close()
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)
        await self.writer.wait_closed()


class HandoffAudio:
    sample_rate = 48000

    def __init__(self):
        self.until = 0.0

    @property
    def queued_duration(self):
        return max(0.0, self.until - time.monotonic())

    async def aclose(self):
        self.until = 0.0


class PairedClock:
    """Worker-compatible clock whose sole publisher lives in the CLI process."""

    def __init__(self, writer, audio, video, epoch, startup=None):
        self.writer, self.audio, self.video = writer, audio, video
        self.epoch, self.startup = epoch, startup
        self.captured = deque(maxlen=50)
        self.max_lateness_ms = 0.0
        self.closed = False

    async def push_pair(self, frame, pcm):
        import numpy as np
        from .playback import frame_id

        epoch, position, valid = getattr(
            frame, "playback_position", (self.epoch(), 0, False)
        )
        if epoch != self.epoch():
            if valid:
                return
            epoch, position = self.epoch(), 0
        frame.playback_position = (epoch, position, valid)
        audible = bool(len(pcm) and np.mean(pcm.astype(np.float32) ** 2) > 48**2)
        frame.playback_audible = audible
        if self.video.frame_transform:
            frame = self.video.frame_transform(frame)
            frame.playback_position = (epoch, position, valid)
        result = await self.writer.pair(bytes(frame.data), pcm, epoch, position, valid)
        if not result["accepted"] or epoch != self.epoch():
            return
        self.audio.until = time.monotonic() + max(0, result.get("queue_ms", 0)) / 1000
        self.video.rate_inputs += 1
        if self.startup and audible:
            self.startup.mark("first_audio_captured")
        if result["video"]:
            self.video.rate_outputs += 1
            self.video.ledger.capture(
                frame_id(epoch, position, valid), epoch, position, valid
            )
            frame.playback_audible = audible
            if self.video.on_capture:
                self.video.on_capture(frame, epoch, valid)
            self.captured.append(time.monotonic())
            if self.startup:
                self.startup.mark("first_video_captured")
        else:
            self.video.rate_limited_frames += 1

    async def mute_audio(self):
        if not self.writer.closed:
            await self.writer.cancel(self.epoch())
        self.audio.until = 0.0

    clear_queue = mute_audio

    async def aclose(self):
        self.closed = True
        await self.writer.close()

    @property
    def actual_fps(self):
        if len(self.captured) < 2:
            return 0.0
        return (len(self.captured) - 1) / (self.captured[-1] - self.captured[0])


async def activate_handoff(worker):
    spec = getattr(worker, "paired_handoff", None)
    if not spec:
        return
    writer = await PairWriter.connect(spec["port"], spec["token"])
    try:
        await worker.sync.aclose()
        await worker.audio.aclose()
        worker.audio = HandoffAudio()
        worker.sync = PairedClock(
            writer,
            worker.audio,
            worker.video,
            lambda: worker.buffer.epoch,
            worker.startup,
        )
    except BaseException:
        await writer.close()
        raise
