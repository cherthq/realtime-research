"""Generated speech can race backend progress; keep final results and cancellation."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gpt_live_trial.agent import LiveAgent
from gpt_live_trial.test_agent import Sink, block
from gpt_live_trial.test_delegation import make_tools, spoken_updates
from realtime.web_search import SearchResult


def hold_progress(tools):
    """Control the race explicitly instead of relying on OS timer precision."""
    allow, done = asyncio.Event(), asyncio.Event()
    original = tools._progress
    tools.progress_delay = 0

    async def progress(*args):
        try:
            await allow.wait()
            await original(*args)
        finally:
            done.set()

    tools._progress = progress
    return allow, done


@pytest.mark.parametrize("tool", ["web", "camera"])
def test_provider_output_makes_progress_quiet_but_preserves_result(tool):
    async def scenario():
        tools = make_tools()
        started, release = asyncio.Event(), asyncio.Event()
        allow_progress, progress_done = hold_progress(tools)

        async def lookup(*args, **kwargs):
            started.set()
            await release.wait()
            return SearchResult("ok", "The verified answer is forty two.")

        tools.route = AsyncMock(return_value=[(tool, "check the answer")])
        tools.search.search = tools.read_camera = lookup
        try:
            tools.dispatch(
                {"offset_ms": 6000, "delegation": {"id": "d1", "target": "client"}}
            )
            await asyncio.wait_for(started.wait(), 1)
            tools.output_started()
            allow_progress.set()
            await asyncio.wait_for(progress_done.wait(), 1)
            assert not spoken_updates(tools)
            quiet = tools.agent.send.await_args
            assert quiet.args == ("session.thinking.append",)
            assert "still running" in quiet.kwargs["content"]
            assert tools.counts["progress_quiet_after_output"] == 1
            release.set()
            await asyncio.wait_for(tools.task, 1)
            assert len(spoken_updates(tools)) == 1
            assert "forty two" in spoken_updates(tools)[0]
            assert tools.counts["results_sent"] == 1
        finally:
            release.set()
            await tools.close()

    asyncio.run(scenario())


def test_old_request_speech_cannot_suppress_new_request_progress():
    async def scenario():
        tools = make_tools()
        started, release = asyncio.Event(), asyncio.Event()
        allow_progress, progress_done = hold_progress(tools)

        async def lookup(*args, **kwargs):
            started.set()
            await release.wait()
            return SearchResult("ok", "The new answer.")

        tools.route = AsyncMock(return_value=[("web", "new question")])
        tools.search.search = lookup
        try:
            tools.dispatch(
                {"offset_ms": 6000, "delegation": {"id": "d1", "target": "client"}}
            )
            await asyncio.wait_for(started.wait(), 1)
            tools.output_started()
            old = tools.task
            tools.cancel()
            await asyncio.gather(old, return_exceptions=True)
            started.clear()
            progress_done.clear()
            tools.dispatch(
                {"offset_ms": 6000, "delegation": {"id": "d2", "target": "client"}}
            )
            await asyncio.wait_for(started.wait(), 1)
            allow_progress.set()
            await asyncio.wait_for(progress_done.wait(), 1)
            updates = spoken_updates(tools)
            assert len(updates) == 1 and "still running" in updates[0]
            assert tools.agent.send.await_args.kwargs["delegation_id"] == "d2"
            release.set()
            await asyncio.wait_for(tools.task, 1)
            assert tools.counts["results_sent"] == 1
            assert tools.counts["cancelled"] == 1
        finally:
            release.set()
            await tools.close()

    asyncio.run(scenario())


def test_only_unmuted_generated_speech_marks_lookup_output():
    async def scenario():
        agent = LiveAgent(None, Sink())
        output = Mock()
        agent.tools = SimpleNamespace(output_started=output)
        await agent._audio(block(False, 100))
        output.assert_not_called()
        agent.muting = True
        await agent._audio(block(True, 100))
        output.assert_not_called()
        await agent._audio(block(False, 200))
        assert not agent.muting
        output.assert_not_called()
        await agent._audio(block(True, 100))
        assert output.called and agent.sink.buffer.active

    asyncio.run(scenario())
