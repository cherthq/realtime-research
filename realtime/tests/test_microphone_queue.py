import asyncio
from types import SimpleNamespace as Obj
from livekit.rtc._utils import RingQueue
from realtime.microphone_queue import observe_microphone


def test_half_second_stall_keeps_all_frames_and_overflow_is_observable():
    async def run():
        stream = Obj(_queue=RingQueue(10))
        queue = observe_microphone(stream)
        for i in range(25):
            queue.put(Obj(frame=Obj(samples_per_channel=960), index=i))
        assert [(await queue.get()).index for _ in range(25)] == list(range(25))
        assert queue.dropped_samples == 0
        for i in range(101):
            queue.put(Obj(frame=Obj(samples_per_channel=960), index=i))
        assert queue.dropped_frames == 1
        assert queue.dropped_samples == 960
        assert queue.high_water == 100

    asyncio.run(run())
