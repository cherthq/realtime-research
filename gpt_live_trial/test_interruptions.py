"""Explicit spoken cancellations should clear old media without cutting backchannels."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gpt_live_trial.agent import LiveAgent
from gpt_live_trial.test_agent import Sink, block


@pytest.mark.parametrize(
    "prefix,continuation",
    [
        ("Please", " stop talking."),
        ("Actually,", " cancel that search."),
        ("Never", " mind."),
        ("Okay,", " hold on."),
        ("Mm-hm,", " actually cancel that."),
    ],
)
def test_explicit_interruption_clears_queued_media_once(prefix, continuation):
    async def scenario():
        sink = Sink()
        agent = LiveAgent(None, sink)
        agent.send = AsyncMock()
        await agent._audio(block(True, 200))
        assert sink.buffer.active
        await agent._caller(dict(start_ms=1000, end_ms=1200, delta=prefix))
        assert sink.cuts == 0
        agent.send.assert_not_awaited()
        await agent._caller(dict(start_ms=1200, end_ms=1500, delta=continuation))
        assert sink.cuts == 1 and not sink.buffer.active
        await agent._caller(dict(start_ms=1500, end_ms=1600, delta=" Thanks."))
        assert sink.cuts == 1
        agent.send.assert_awaited_once()
        assert agent.send.await_args.args == ("session.instructions.append",)
        assert agent.send.await_args.kwargs["delegation_id"] is None
        # Preserve the established late-audio suppression and next-reply recovery.
        await agent._audio(block(True, 100))
        assert sink.begins == 1 and not sink.buffer.active
        await agent._audio(block(False, 200))
        await agent._audio(block(True, 100))
        assert sink.begins == 2 and sink.buffer.active

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "text",
    [
        "Mm-hm.",
        "Please go on.",
        "Okay, yeah.",
    ],
)
def test_acknowledgements_and_non_stop_phrases_keep_playing(text):
    async def scenario():
        sink = Sink()
        agent = LiveAgent(None, sink)
        agent.send = AsyncMock()
        await agent._audio(block(True, 200))
        await agent._caller(dict(start_ms=1000, end_ms=1400, delta=text))
        assert sink.cuts == 0 and sink.buffer.active
        agent.send.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "text",
    [
        "Could you explain that?",
        "Actually, I meant the blue one.",
        "No, the other one.",
        "Can you explain stop signs?",
        "Hello",
        "No",
    ],
)
def test_substantive_overlap_yields_without_a_stop_keyword(text):
    async def scenario():
        sink = Sink()
        agent = LiveAgent(None, sink)
        agent.send = AsyncMock()
        agent.sent_samples = 24000 * 5
        await agent._audio(block(True, 200))
        sink.server_played_ms = lambda: 200
        await agent._caller(dict(start_ms=6000, end_ms=6500, delta=text))
        assert sink.cuts == 1 and agent.barge_ins == 1
        assert not sink.buffer.active
        await agent._caller(dict(start_ms=6500, end_ms=6800, delta=" More details."))
        assert sink.cuts == 1

    asyncio.run(scenario())


def test_late_asr_of_original_question_does_not_cancel_its_answer():
    async def scenario():
        sink = Sink()
        agent = LiveAgent(None, sink)
        agent.send = AsyncMock()
        agent.sent_samples = 24000 * 5
        await agent._audio(block(True, 200))
        await agent._caller(
            dict(start_ms=3000, end_ms=4900, delta="Could you explain that?")
        )
        assert sink.cuts == 0 and sink.buffer.active
        agent.send.assert_not_awaited()

    asyncio.run(scenario())


def test_continuing_original_question_does_not_cut_premature_model_reply():
    async def scenario():
        sink = Sink()
        agent = LiveAgent(None, sink)
        agent.send = AsyncMock()
        await agent._caller(
            dict(start_ms=3000, end_ms=4400, delta="Why is a sunset red?")
        )
        agent.sent_samples = 24000 * 5
        await agent._audio(block(True, 200))
        await agent._caller(
            dict(start_ms=4600, end_ms=6000, delta=" Give me a short answer.")
        )
        assert sink.cuts == 0 and sink.buffer.active
        # A distinct later utterance still interrupts the same generated answer.
        agent.sent_samples = 24000 * 8
        sink.server_played_ms = lambda: 2000
        await agent._caller(dict(start_ms=7200, end_ms=7600, delta="Hello."))
        assert sink.cuts == 1 and agent.barge_ins == 1
        assert agent.diagnostics()["barge_in_events"][0]["caller_start_ms"] == 7200

    asyncio.run(scenario())


def test_question_split_by_asr_pause_does_not_cancel_unplayed_answer():
    async def scenario():
        sink = Sink()
        sink.server_played_ms = lambda: 0
        agent = LiveAgent(None, sink)
        agent.send = AsyncMock()
        await agent._caller(dict(start_ms=4200, end_ms=4600, delta="Hello."))
        agent.sent_samples = int(24 * 5412.5)
        await agent._audio(block(True, 200))
        # Reproduced trace: GPT-Live answers the greeting before ASR delivers
        # the question following the pause. No paired voice has played yet.
        agent.sent_samples = 24 * 6242
        await agent._caller(dict(start_ms=5600, end_ms=5800, delta="What should"))
        assert sink.cuts == 0 and not agent.muting
        # Delayed recognition must not become a barge-in just because playback
        # has now begun. Pin the first playout boundary for subsequent deltas.
        agent.sent_samples = 24 * 9000
        sink.server_played_ms = lambda: 200
        await agent._audio(block(False, 20))
        await agent._caller(dict(start_ms=7000, end_ms=7500, delta="I call you?"))
        assert sink.cuts == 0
        agent.send.assert_not_awaited()
        agent.sent_samples = 24 * 11000
        sink.server_played_ms = lambda: 1800
        await agent._caller(
            dict(start_ms=10000, end_ms=10300, delta="Actually, another question.")
        )
        assert sink.cuts == 1 and agent.barge_ins == 1
        assert agent.barge_in_events[0]["response_playback_input_ms"] == 8800

    asyncio.run(scenario())


def test_cancel_notifies_live_model_even_when_result_arrived_and_media_is_idle():
    async def scenario():
        sink = Sink()
        agent = LiveAgent(None, sink)
        agent.send = AsyncMock()
        agent.tools = SimpleNamespace(caller=Mock(), cancel=Mock())
        await agent._caller(
            dict(start_ms=1000, end_ms=1200, delta="Sorry, cancel that.")
        )
        assert sink.cuts == 0
        agent.tools.cancel.assert_called_once()
        agent.send.assert_awaited_once()
        event = agent.send.await_args
        assert event.args == ("session.instructions.append",)
        assert event.kwargs["delegation_id"] is None
        assert "replacement request" in event.kwargs["content"]
        assert len(event.kwargs["content"].encode("utf-8")) <= 480
        await agent._caller(
            dict(start_ms=1200, end_ms=1400, delta=" Tell me two plus three.")
        )
        agent.send.assert_awaited_once()
        assert "two plus three" in agent.caller_text

    asyncio.run(scenario())
