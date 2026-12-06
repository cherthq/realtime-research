"""Observable bounded ingress for pinned livekit-rtc 1.2 AudioStream.

The SDK's default bounded ring silently evicts old frames. Replace only its
private queue, before the stream task runs, and fail the call on real loss.
Keep this compatibility shim isolated and test it when changing SDK versions.
"""

from livekit.rtc._utils import RingQueue


class MicrophoneQueue(RingQueue):
    def __init__(self, capacity=100):
        super().__init__(capacity)
        self.dropped_frames = self.dropped_samples = self.high_water = 0

    def put(self, item):
        if self._capacity > 0 and len(self._queue) == self._capacity:
            oldest = self._queue[0]
            if oldest is not None:
                self.dropped_frames += 1
                self.dropped_samples += oldest.frame.samples_per_channel
        super().put(item)
        self.high_water = max(self.high_water, len(self._queue))

    def snapshot(self):
        return dict(
            capacity_frames=self._capacity,
            high_water_frames=self.high_water,
            dropped_frames=self.dropped_frames,
            dropped_samples=self.dropped_samples,
            scope="SDK_ingress_queue_only_not_network_packet_loss",
        )


def observe_microphone(stream):
    old = getattr(stream, "_queue", None)
    if not isinstance(old, RingQueue) or old._queue:
        raise RuntimeError(
            "Unsupported AudioStream queue; update the ingress compatibility shim"
        )
    queue = MicrophoneQueue()
    stream._queue = queue
    return queue
