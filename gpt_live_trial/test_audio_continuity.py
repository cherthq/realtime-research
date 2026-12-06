"""Keep provider pauses intact through continuous native chunk assembly."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from gpt_live_trial.agent import LiveAgent
from gpt_live_trial.test_agent import Sink, block
from realtime.continuous import ContinuousTimeline
from realtime.contracts import FRAME_SAMPLES
from realtime.streaming import LOOKAHEAD_SAMPLES, chunk_frames

EXPERIMENT = SimpleNamespace(gpt_live_preserve_pauses=True)


class PlayingSink(Sink):
    def __init__(self):
        super().__init__()
        self.continuous_runner = SimpleNamespace(timeline=ContinuousTimeline())
        self.continuous_runner.timeline.take(self.buffer)
        self.playing = True

    @property
    def response_active(self):
        return self.buffer.active or (self.begins > 0 and self.playing)


@pytest.mark.parametrize("pause_ms", [200, 350, 450, 800, 1500])
def test_pauses_preserve_pcm_through_native_chunks(pause_ms):
    async def run():
        sink = PlayingSink()
        agent = LiveAgent(EXPERIMENT, sink)
        expected = []
        resampler = agent.out_resampler

        def capture(pcm):
            samples = resampler.push(pcm)
            expected.append(samples.copy())
            return samples

        agent.out_resampler = SimpleNamespace(push=capture)
        timeline = sink.continuous_runner.timeline
        # Distinct voiced regions make repetition, omission and inserted pauses
        # observable without a GPU, voice API or codec obscuring sample equality.
        parts = []
        for index in range(4):
            t = np.arange(14400) / 24000
            parts.append(
                (4000 * np.sin(2 * np.pi * (300 + index * 100) * t)).astype("<i2")
            )
            parts.append(np.zeros(24 * (pause_ms if index < 3 else 2200), dtype="<i2"))
        source = np.concatenate(parts)
        published, valid_counts = [], []
        for offset in range(0, len(source), 480):
            pcm = source[offset : offset + 480].tobytes()
            await agent._audio(pcm)
            count = chunk_frames(timeline.position) * FRAME_SAMPLES
            if sink.buffer.active and (
                not sink.buffer.receiving
                or len(sink.buffer.samples) >= count + LOOKAHEAD_SAMPLES
            ):
                audio, _, valid = timeline.take(sink.buffer)
                published.append(audio.pcm)
                valid_counts.append((valid, len(audio.pcm)))
        actual = np.concatenate(published)
        original = np.concatenate(expected)
        assert len(actual) > 48000 * (2.4 + 3 * pause_ms / 1000)
        np.testing.assert_array_equal(actual, original[: len(actual)])
        assert all(valid == count for valid, count in valid_counts)
        assert sink.begins == 1

    asyncio.run(run())


def test_tail_does_not_discard_voiced_samples_when_generation_is_behind():
    async def run():
        sink = PlayingSink()
        agent = LiveAgent(EXPERIMENT, sink)
        await agent._audio(block(True, 2600))
        await agent._audio(block(False, 420))
        assert agent.active and sink.buffer.receiving
        assert len(sink.buffer.samples) > 48000 * 2.9
        assert agent.paused_samples == 0

    asyncio.run(run())


def test_cut_discards_deferred_pause_and_late_speech_cannot_resume_old_epoch():
    async def run():
        sink = PlayingSink()
        agent = LiveAgent(EXPERIMENT, sink)
        await agent._audio(block(True, 600))
        await agent._audio(block(False, 1000))
        assert not agent.active and agent.paused_samples
        old_epoch = sink.buffer.epoch
        await agent._cut()
        assert not agent.paused_audio and not agent.paused_samples
        assert sink.buffer.epoch != old_epoch
        await agent._audio(block(True, 200))
        assert sink.buffer.epoch != old_epoch
        assert agent.synthesized_samples < 48000

    asyncio.run(run())


def test_finished_playback_releases_deferred_silence_before_next_reply():
    async def run():
        sink = PlayingSink()
        agent = LiveAgent(EXPERIMENT, sink)
        await agent._audio(block(True, 600))
        await agent._audio(block(False, 1000))
        assert agent.paused_samples
        sink.continuous_runner.timeline.take(sink.buffer)
        sink.playing = False
        await agent._audio(block(False, 200))
        assert agent.segment is None and not agent.paused_samples
        await agent._audio(block(True, 100))
        assert sink.begins == 2 and agent.synthesized_samples < 48000

    asyncio.run(run())


def test_deferred_silence_is_bounded():
    sink = PlayingSink()
    agent = LiveAgent(EXPERIMENT, sink)
    agent._defer_paused_audio(
        np.zeros(sink.buffer.max_pending_seconds * 48000, np.int16)
    )
    with pytest.raises(ValueError, match="queue bound"):
        agent._defer_paused_audio(np.zeros(1, np.int16))


def test_unqualified_tail_experiment_does_not_change_default_short_reply_flush():
    async def run():
        sink = PlayingSink()
        agent = LiveAgent(None, sink)
        await agent._audio(block(True, 180))
        await agent._audio(block(False, 420))
        assert not agent.active and not sink.buffer.receiving
        assert not agent.paused_samples
        assert not agent.diagnostics()["preserve_pauses"]

    asyncio.run(run())
