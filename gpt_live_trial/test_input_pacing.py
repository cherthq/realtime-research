"""Exercise network batches, long clocks and loss-free paced agent uploads."""

import asyncio
import base64
import json
from unittest.mock import AsyncMock

import numpy as np
import pytest

from .agent import LiveAgent, RATE, FRAME
from .input_pacing import AudioInputPacer
from .test_agent import Sink


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    async def sleep(self, seconds):
        self.now += seconds


def test_batched_audio_and_long_idle_cannot_buy_an_unbounded_burst():
    async def scenario():
        clock = Clock()
        p = AudioInputPacer(RATE, clock=clock, sleep=clock.sleep)
        for batch in range(3):
            clock.now += 10
            start = clock.now
            for _ in range(50):
                await p.wait(FRAME)
                p.record_send(FRAME)
            assert clock.now - start >= (1 - p.BURST_SECONDS) / p.SPEED - 1e-8
        assert p.diagnostics()["peak_audio_sent_in_one_second_ms"] <= 1100

    asyncio.run(scenario())


def test_ten_minutes_of_realtime_capture_does_not_accumulate_pacing_delay():
    async def scenario():
        clock = Clock()
        p = AudioInputPacer(RATE, clock=clock, sleep=clock.sleep)
        for i in range(30000):
            clock.now = max(clock.now, i * 0.02)
            await p.wait(FRAME)
            p.record_send(FRAME)
        assert p.wait_seconds < 1e-6
        assert p.diagnostics()["peak_audio_sent_in_one_second_ms"] <= 1020
        assert len(p.sent) <= 51

    asyncio.run(scenario())


def test_early_timer_wakeup_rechecks_available_credit():
    async def scenario():
        clock = Clock()
        count = 0

        async def early_sleep(seconds):
            nonlocal count
            count += 1
            clock.now += seconds / 2 if count == 1 else seconds

        p = AudioInputPacer(RATE, clock=clock, sleep=early_sleep)
        for _ in range(3):
            await p.wait(FRAME)
        assert count == 2 and clock.now >= 0.02 / p.SPEED - 1e-8

    asyncio.run(scenario())


def test_uplink_splits_large_batch_preserves_samples_and_respects_pacing():
    async def scenario():
        agent = LiveAgent(None, Sink())
        clock = Clock()
        agent.input_pacer = AudioInputPacer(RATE, clock=clock, sleep=clock.sleep)
        expected = np.arange(RATE + 137, dtype=np.int16)
        agent.in_resampler = type("AlreadyResampled", (), {"push": lambda self, x: x})()
        sent, timestamps = [], []

        async def send(kind, **fields):
            assert kind == "session.input_audio.append"
            packet = np.frombuffer(base64.b64decode(fields["audio"]), dtype="<i2")
            assert 0 < len(packet) <= FRAME
            sent.append(packet)
            timestamps.append(clock.now)
            if sum(map(len, sent)) == len(expected):
                agent.closed = True

        agent.send = send
        agent.input.put_nowait(expected)
        await agent._uplink()
        np.testing.assert_array_equal(np.concatenate(sent), expected)
        assert agent.sent_samples == len(expected) and not agent.failure
        assert timestamps[-1] - timestamps[0] > 0.9

    asyncio.run(scenario())


def test_close_during_pacing_does_not_send_a_late_packet():
    async def scenario():
        agent = LiveAgent(None, Sink())
        agent.in_resampler = type("AlreadyResampled", (), {"push": lambda self, x: x})()

        async def close_while_waiting(samples):
            agent.closed = True

        agent.input_pacer.wait = close_while_waiting
        agent.send = AsyncMock()
        agent.input.put_nowait(np.zeros(FRAME, dtype=np.int16))
        await agent._uplink()
        agent.send.assert_not_called()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "code,expected",
    [
        ("input_audio_rate_limit_exceeded", "input_audio_rate_limit_exceeded"),
        ("untrusted payload with private data", None),
    ],
)
def test_provider_error_keeps_only_a_safe_code_and_stops_without_replay(code, expected):
    async def scenario():
        agent = LiveAgent(None, Sink())

        class Socket:
            async def __aiter__(self):
                yield json.dumps(
                    {"type": "error", "error": {"code": code, "message": "private"}}
                )

            close = AsyncMock()

        agent.ws = Socket()
        await agent._downlink()
        await asyncio.gather(*agent.tasks)
        assert agent.failure and agent.provider_error_code == expected
        assert agent.sent_samples == 0
        assert "private" not in json.dumps(agent.diagnostics())

    asyncio.run(scenario())
