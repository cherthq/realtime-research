"""Latest camera frame only; CPU encoding never runs on the media event loop."""

import asyncio
import base64
import io
import time

from PIL import Image
from livekit import rtc


class CameraInput:
    def __init__(self):
        self.frame = None
        self.received_at = 0.0
        self.generation = 0
        self.track_sid = None
        self.task = None
        self.error = None
        self.closed = False
        self._readers = set()
        self._finalizing_readers = set()
        self._reader_errors = []
        self._closing = None

    def attach(self, track, sid):
        if self.closed:
            return
        self.clear()
        self.error = None
        self.track_sid = sid
        self.task = asyncio.create_task(self._read(track))
        self._readers.add(self.task)
        self.task.add_done_callback(self._reader_done)

    def _reader_done(self, task):
        self._readers.discard(task)
        self._finalizing_readers.discard(task)
        if not task.cancelled():
            error = task.exception()
            if error is not None:
                self._reader_errors.append(error)

    def clear(self):
        self.generation += 1
        if (
            self.task
            and not self.task.done()
            and not self.task.cancelling()
            and self.task not in self._finalizing_readers
        ):
            self.task.cancel()
        self.task = None
        self.frame, self.track_sid, self.received_at = None, None, 0.0

    async def _read(self, track):
        reader = asyncio.current_task()
        stream = None
        try:
            stream = rtc.VideoStream(track, capacity=1)
            async for event in stream:
                if self.task is not reader:
                    return
                # LiveKit sends tiny VP8/H.264 blank frames when flushing a
                # closed track. They are not current camera evidence. Revoke
                # the previous image before the sampling throttle, including
                # in-flight vision results, but keep reading for recovery.
                if min(event.frame.width, event.frame.height) <= 8:
                    self.generation += 1
                    self.frame, self.received_at = None, 0.0
                    continue
                now = time.monotonic()
                if now - self.received_at >= 1:
                    self.frame, self.received_at = event.frame, now
        except asyncio.CancelledError:
            raise
        except Exception:
            if self.task is reader:
                self.error = "Camera stream unavailable"
                self.frame = None
        finally:
            self._finalizing_readers.add(asyncio.current_task())
            # A reader can end/fail before a room mute or unsubscribe event.
            # Revoke its frame and any in-flight vision result immediately,
            # before asynchronous SDK cleanup. An old reader must never clear
            # a replacement track attached while it was shutting down.
            if self.task is reader:
                self.generation += 1
                self.frame, self.track_sid, self.received_at = None, None, 0.0
            try:
                if stream is not None:
                    await stream.aclose()
            finally:
                if self.task is asyncio.current_task():
                    self.task = None

    @staticmethod
    def encode(frame):
        rgb = (
            frame
            if frame.type == rtc.VideoBufferType.RGB24
            else frame.convert(rtc.VideoBufferType.RGB24)
        )
        image = Image.frombytes("RGB", (rgb.width, rgb.height), bytes(rgb.data))
        image.thumbnail((640, 480))
        output = io.BytesIO()
        image.save(output, "JPEG", quality=80)
        return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode()

    async def snapshot(self):
        generation, frame = self.generation, self.frame
        if frame is None or time.monotonic() - self.received_at > 2:
            return None
        try:
            image = await asyncio.wait_for(asyncio.to_thread(self.encode, frame), 0.2)
        except Exception:
            # A missing/unsupported camera frame must not break a voice turn.
            return None
        return image if generation == self.generation else None

    async def close(self):
        self.closed = True
        if self._closing is None:
            self._closing = asyncio.create_task(self._close())
            self._closing.add_done_callback(
                lambda task: task.exception() if not task.cancelled() else None
            )
        await asyncio.shield(self._closing)

    async def _close(self):
        self.clear()
        readers = tuple(self._readers)
        for task in readers:
            if (
                not task.done()
                and not task.cancelling()
                and task not in self._finalizing_readers
            ):
                task.cancel()
        await asyncio.gather(*readers, return_exceptions=True)
        if self._reader_errors:
            raise self._reader_errors[0]
