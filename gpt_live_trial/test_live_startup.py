"""A lost handshake may retry once; an active conversation must never replay."""

import asyncio
import json
from unittest.mock import AsyncMock, patch

import pytest
from websockets.exceptions import ConnectionClosedError, InvalidStatus
from websockets.http11 import Response
from websockets.datastructures import Headers

from realtime.config import Settings
from gpt_live_trial.agent import LiveAgent
from gpt_live_trial.test_agent import Sink


def agent():
    return LiveAgent(Settings(_env_file=None, openai_api_key="test-only"), Sink())


def socket(reply=None, error=None):
    return type(
        "Socket",
        (),
        {
            "send": AsyncMock(),
            "close": AsyncMock(),
            "recv": AsyncMock(
                side_effect=error,
                return_value=json.dumps(
                    reply
                    or {"type": "session.started", "session": {"model": "gpt-live-1.1"}}
                ),
            ),
        },
    )()


def test_lost_socket_before_acceptance_retries_once_without_replaying_audio():
    async def scenario():
        a = agent()
        lost = socket(error=ConnectionClosedError(None, None))
        ready = socket()

        async def idle():
            await asyncio.Event().wait()

        a._uplink = a._downlink = idle
        with patch(
            "gpt_live_trial.agent.connect", AsyncMock(side_effect=[lost, ready])
        ) as connect:
            await a.start()
            assert connect.await_count == a.startup_attempts == 2
            assert (
                a.startup_state == "ready"
                and a.startup_error_type == "ConnectionClosedError"
            )
            lost.close.assert_awaited_once()
            assert len(a.tasks) == 2 and a.sent_samples == 0
            for ws in (lost, ready):
                assert [
                    json.loads(c.args[0])["type"] for c in ws.send.await_args_list
                ] == ["session.start"]
            a.finalized.set()
            await a.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "reply",
    [
        {"type": "error", "error": {"code": "invalid_api_key"}},
        {"type": "session.started", "session": {"model": "wrong-model"}},
    ],
)
def test_rejected_session_is_not_retried(reply):
    async def scenario():
        a = agent()
        ws = socket(reply)
        with patch(
            "gpt_live_trial.agent.connect", AsyncMock(return_value=ws)
        ) as connect:
            with pytest.raises(RuntimeError):
                await a.start()
            assert connect.await_count == 1 and not a.tasks and a.tools is None
            assert a.startup_state == "failed"
            ws.close.assert_awaited_once()

    asyncio.run(scenario())


def test_repeated_transport_failure_stops_after_two_attempts():
    async def scenario():
        a = agent()
        with patch(
            "gpt_live_trial.agent.connect", AsyncMock(side_effect=OSError("network"))
        ) as connect:
            with pytest.raises(OSError):
                await a.start()
            assert connect.await_count == 2 and not a.tasks and a.tools is None

    asyncio.run(scenario())


def test_http_auth_denial_is_not_retried():
    async def scenario():
        a = agent()
        denial = InvalidStatus(Response(401, "Unauthorized", Headers()))
        with patch(
            "gpt_live_trial.agent.connect", AsyncMock(side_effect=denial)
        ) as connect:
            with pytest.raises(InvalidStatus):
                await a.start()
            assert connect.await_count == 1 and not a.tasks
            assert a.startup_state == "failed"

    asyncio.run(scenario())


def test_overall_startup_deadline_closes_pending_socket():
    async def scenario():
        a = agent()
        ws = socket()

        async def never_ready():
            await asyncio.Event().wait()

        ws.recv.side_effect = never_ready
        with (
            patch("gpt_live_trial.agent.STARTUP_TIMEOUT_SECONDS", 0.02),
            patch(
                "gpt_live_trial.agent.connect", AsyncMock(return_value=ws)
            ) as connect,
        ):
            with pytest.raises(TimeoutError):
                await a.start()
            ws.close.assert_awaited_once()
            assert connect.await_count == 1 and not a.tasks
            assert (
                a.startup_state == "failed" and a.startup_error_type == "TimeoutError"
            )

    asyncio.run(scenario())


def test_cancellation_during_retry_cleanup_closes_once_and_finishes_cleanup():
    async def scenario():
        a = agent()
        ws = socket(error=ConnectionClosedError(None, None))
        closing, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def slow_close():
            closing.set()
            await release.wait()
            finished.set()

        ws.close.side_effect = slow_close
        with patch(
            "gpt_live_trial.agent.connect", AsyncMock(return_value=ws)
        ) as connect:
            task = asyncio.create_task(a.start())
            await asyncio.wait_for(closing.wait(), 1)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            ws.close.assert_awaited_once()
            assert finished.is_set() and a.ws is None
            assert connect.await_count == 1 and not a.tasks

    asyncio.run(scenario())


def test_cancellation_during_ready_wait_closes_socket_without_retry():
    async def scenario():
        a = agent()
        ws = socket()
        waiting = asyncio.Event()

        async def wait_ready():
            waiting.set()
            await asyncio.Event().wait()

        ws.recv.side_effect = wait_ready
        with patch(
            "gpt_live_trial.agent.connect", AsyncMock(return_value=ws)
        ) as connect:
            task = asyncio.create_task(a.start())
            await asyncio.wait_for(waiting.wait(), 1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert connect.await_count == 1 and not a.tasks
            assert a.startup_state == "cancelled"
            ws.close.assert_awaited_once()

    asyncio.run(scenario())
