"""Camera evidence must not outlive stream data or transport flush frames."""

import asyncio
import threading
from types import SimpleNamespace as Obj

import pytest
from livekit import rtc

from realtime.camera import CameraInput


class Stream:
    def __init__(self, delayed_close=False):
        self.queue = asyncio.Queue()
        self.consumed = asyncio.Event()
        self.closing = asyncio.Event()
        self.release_close = asyncio.Event()
        if not delayed_close:
            self.release_close.set()

    def __aiter__(self):
        return self

    async def __anext__(self):
        self.consumed.set()
        value = await self.queue.get()
        if value is None:
            raise StopAsyncIteration
        if isinstance(value, Exception):
            raise value
        return Obj(frame=value)

    async def aclose(self):
        self.closing.set()
        await self.release_close.wait()

    async def feed(self, value):
        self.consumed.clear()
        await self.queue.put(value)
        await asyncio.wait_for(self.consumed.wait(), 1)


def image(width=320, height=240, level=70):
    return rtc.VideoFrame(
        width, height, rtc.VideoBufferType.RGB24, bytes([level]) * width * height * 3
    )


@pytest.mark.parametrize("size", [2, 8])
def test_flush_revokes_frame_and_same_reader_recovers(monkeypatch, size):
    async def run():
        stream = Stream()
        monkeypatch.setattr(rtc, "VideoStream", lambda *a, **k: stream)
        camera = CameraInput()
        camera.attach(object(), "shared")
        await stream.consumed.wait()
        try:
            await stream.feed(image())
            generation = camera.generation
            task = camera.task
            assert await camera.snapshot() is not None
            # Arrives inside the one-second snapshot throttle: revoke immediately.
            await stream.feed(image(size, size, 0))
            assert camera.frame is None
            assert camera.generation > generation
            assert await camera.snapshot() is None
            assert camera.track_sid == "shared" and camera.task is task
            await stream.feed(image(level=110))
            assert camera.frame.width == 320
            assert await camera.snapshot() is not None
            assert camera.task is task and not task.done()
        finally:
            await camera.close()

    asyncio.run(run())


def test_normal_black_camera_frame_remains_valid(monkeypatch):
    async def run():
        stream = Stream()
        monkeypatch.setattr(rtc, "VideoStream", lambda *a, **k: stream)
        camera = CameraInput()
        camera.attach(object(), "dark-room")
        await stream.consumed.wait()
        try:
            await stream.feed(image(level=0))
            assert camera.frame is not None
            assert await camera.snapshot() is not None
        finally:
            await camera.close()

    asyncio.run(run())


def test_flush_revokes_encoding_already_in_flight(monkeypatch):
    async def run():
        stream = Stream()
        monkeypatch.setattr(rtc, "VideoStream", lambda *a, **k: stream)
        camera = CameraInput()
        camera.attach(object(), "shared")
        await stream.consumed.wait()
        entered, release = threading.Event(), threading.Event()

        def encode(frame):
            entered.set()
            assert release.wait(1)
            return "data:image/jpeg;base64,old-image"

        monkeypatch.setattr(camera, "encode", encode)
        try:
            await stream.feed(image())
            snapshot = asyncio.create_task(camera.snapshot())
            await asyncio.wait_for(asyncio.to_thread(entered.wait), 1)
            await stream.feed(image(8, 8, 0))
            release.set()
            assert await snapshot is None
        finally:
            release.set()
            await camera.close()

    asyncio.run(run())


def test_flush_discards_pending_live_vision_answer(monkeypatch):
    from gpt_live_trial.delegation import LiveTools

    async def run():
        tools = LiveTools.__new__(LiveTools)
        tools.settings = Obj(camera_vision=True)
        tools.agent = Obj(sink=Obj(camera=CameraInput()))
        stream = Stream()
        monkeypatch.setattr(rtc, "VideoStream", lambda *a, **k: stream)
        camera = tools.agent.sink.camera
        camera.attach(object(), "shared")
        await stream.consumed.wait()
        entered, release = asyncio.Event(), asyncio.Event()

        async def vision(**kwargs):
            entered.set()
            await release.wait()
            return Obj(status="completed", output_text="A blue card.")

        tools.client = Obj(responses=Obj(create=vision))
        request = None
        try:
            await stream.feed(image())
            request = asyncio.create_task(
                tools.read_camera("Read the card", camera.generation)
            )
            await asyncio.wait_for(entered.wait(), 1)
            await stream.feed(image(8, 8, 0))
            release.set()
            result = await request
            assert result.status == "camera_unavailable" and not result.summary
        finally:
            release.set()
            if request:
                await asyncio.gather(request, return_exceptions=True)
            await camera.close()

    asyncio.run(run())


def test_flush_as_first_frame_is_not_a_camera_image(monkeypatch):
    async def run():
        stream = Stream()
        monkeypatch.setattr(rtc, "VideoStream", lambda *a, **k: stream)
        camera = CameraInput()
        camera.attach(object(), "new-track")
        await stream.consumed.wait()
        try:
            await stream.feed(image(8, 8, 0))
            assert camera.frame is None and await camera.snapshot() is None
            await stream.feed(image())
            assert await camera.snapshot() is not None
        finally:
            await camera.close()

    asyncio.run(run())


def test_disposal_error_remains_observable(monkeypatch):
    async def run():
        class FailedDisposal(Stream):
            async def aclose(self):
                raise OSError("fixture disposal failure")

        stream = FailedDisposal()
        monkeypatch.setattr(rtc, "VideoStream", lambda *a, **k: stream)
        camera = CameraInput()
        camera.attach(object(), "shared")
        await stream.consumed.wait()
        with pytest.raises(OSError, match="fixture disposal failure"):
            await camera.close()

    asyncio.run(run())


@pytest.mark.parametrize("ending", [None, RuntimeError("fixture stream error")])
def test_eof_and_failure_revoke_before_slow_cleanup(monkeypatch, ending):
    async def run():
        stream = Stream(delayed_close=True)
        monkeypatch.setattr(rtc, "VideoStream", lambda *a, **k: stream)
        camera = CameraInput()
        camera.attach(object(), "old")
        task = camera.task
        await stream.consumed.wait()
        try:
            await stream.feed(image())
            generation = camera.generation
            await stream.queue.put(ending)
            await asyncio.wait_for(stream.closing.wait(), 1)
            assert camera.frame is None and camera.track_sid is None
            assert camera.generation > generation
            assert not task.done()
        finally:
            stream.release_close.set()
            await camera.close()

    asyncio.run(run())


def test_replaced_reader_cannot_clear_new_camera(monkeypatch):
    async def run():
        old, new = Stream(delayed_close=True), Stream()
        streams = iter([old, new])
        monkeypatch.setattr(rtc, "VideoStream", lambda *a, **k: next(streams))
        camera = CameraInput()
        camera.attach(object(), "old")
        old_task = camera.task
        await old.consumed.wait()
        await old.feed(image())
        camera.attach(object(), "new")
        await new.consumed.wait()
        try:
            await new.feed(image(level=120))
            generation = camera.generation
            old.release_close.set()
            await old_task
        except asyncio.CancelledError:
            pass
        finally:
            old.release_close.set()
        try:
            assert camera.generation == generation
            assert camera.track_sid == "new"
            assert await camera.snapshot() is not None
        finally:
            await camera.close()

    asyncio.run(run())
