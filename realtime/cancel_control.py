"""Control receipt reliability, separate from audio/device playback evidence."""

import asyncio
import json
import time


class CancelControl:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.epoch = None
        self.ack = asyncio.Event()
        self.attempts = 0
        self.ack_ms = None
        self.started = None

    def receive(self, payload):
        try:
            if len(payload) > 1024:
                return False
            event = json.loads(payload)
            if event.get("type") != "cancel_ack" or event.get("epoch") != self.epoch:
                return False
        except (ValueError, TypeError, AttributeError):
            return False
        if self.started is None:
            return False
        if not self.ack.is_set():
            self.ack_ms = (self.clock() - self.started) * 1000
            self.ack.set()
        return True

    async def send(self, epoch, publish, *, delays=(0.15, 0.3, 0.6, 1.2)):
        self.epoch, self.started = epoch, self.clock()
        self.ack.clear()
        self.attempts, self.ack_ms = 0, None
        for delay in delays:
            self.attempts += 1
            try:
                await asyncio.wait_for(
                    publish(json.dumps({"type": "cancel", "epoch": epoch})), 1
                )
            except Exception:
                pass
            try:
                await asyncio.wait_for(self.ack.wait(), delay)
                return
            except asyncio.TimeoutError:
                pass

    def snapshot(self):
        return dict(
            epoch=self.epoch,
            attempts=self.attempts,
            acknowledged=self.ack.is_set(),
            acknowledgement_ms=self.ack_ms,
            scope="relay_control_receipt_not_physical_audio_stop",
        )
