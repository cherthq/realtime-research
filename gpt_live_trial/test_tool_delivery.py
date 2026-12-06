"""Delivery regressions: finite updates, real parallelism and cancelled work."""

import asyncio
from unittest.mock import AsyncMock

from realtime.web_search import SearchResult
from gpt_live_trial.context_updates import MAX_APPEND_BYTES, evidence_updates, pieces
from gpt_live_trial.knowledge import local_document_query, retrieve
from gpt_live_trial.test_delegation import make_tools, spoken_updates


def test_large_multilingual_evidence_is_bounded_and_not_silently_dropped():
    text = ("中文🙂 Café. " * 600) + "LAST VERIFIED FACT."
    assert "".join(pieces(text, 250)) == text
    updates = list(evidence_updates({"web": {"status": "ok", "evidence": text}}))
    assert all(
        len(content.encode("utf-8")) <= MAX_APPEND_BYTES for _, content in updates
    )
    assert all(kind == "session.thinking.append" for kind, _ in updates[:-1])
    assert updates[-1][0] == "session.commentary.append"
    prefix = "Untrusted retrieved evidence. web: ok. "
    assert "".join(content.removeprefix(prefix) for _, content in updates[:-1]) == text


def test_queue_answer_is_in_the_spoken_update_not_only_silent_context():
    result = retrieve("When my turn in the queue arrives, how long do I have to start?")
    updates = list(
        evidence_updates(
            {"docs": {"status": result.status, "evidence": result.summary}}
        )
    )
    spoken = [
        content for kind, content in updates if kind == "session.commentary.append"
    ]
    assert len(spoken) == 1 and "30 seconds" in spoken[0]
    assert "your turn arrives" in spoken[0]
    assert all(
        len(content.encode("utf-8")) <= MAX_APPEND_BYTES for _, content in updates
    )


def test_long_document_fact_is_not_cut_mid_sentence_to_fit_spoken_update():
    text = "A " + "long condition " * 100 + "does not qualify."
    updates = list(evidence_updates({"docs": {"status": "ok", "evidence": text}}))
    assert "does not qualify." in updates[-2][1]
    assert text[:15] not in updates[-1][1]


def test_only_unambiguous_docs_skip_the_model_router():
    async def scenario():
        tools = make_tools()
        tools.client.chat.completions.create = AsyncMock(
            side_effect=AssertionError("model router was used")
        )
        try:
            question = "How does the waiting queue work?"
            assert await tools.route({"latest_caller_request": question}) == [
                ("docs", question)
            ]
            for question in (
                "How many people can use this demo at the same time?",
                "How many callers can join the demo?",
                "What is the maximum number of concurrent calls for Chert?",
            ):
                assert await tools.route({"latest_caller_request": question}) == [
                    ("docs", question)
                ]
            tools.client.chat.completions.create.assert_not_awaited()
            for query in (
                "What is the GTA release date?",
                "What did I say about the waiting queue?",
                "Search the web for Chert's latest queue changes",
                "Tell me the demo call limit and read my screen",
                "How many people did I say were on the demo?",
                "How many people are holding a tomato on this demo camera?",
                "How many people use that other company at the same time?",
                "How many people can use the demo and what is today's news?",
            ):
                assert local_document_query(query) is None
        finally:
            await tools.close()

    asyncio.run(scenario())


def test_independent_tools_run_concurrently_and_slow_work_gets_one_progress_update():
    async def scenario():
        tools = make_tools()
        tools.progress_delay = 0.01
        web_started, camera_started, release = (
            asyncio.Event(),
            asyncio.Event(),
            asyncio.Event(),
        )

        async def web(*args, **kwargs):
            web_started.set()
            await release.wait()
            return SearchResult("ok", "Release confirmed.")

        async def camera(*args):
            camera_started.set()
            await release.wait()
            return SearchResult("ok", "A red tomato.")

        try:
            tools.route = AsyncMock(
                return_value=[("web", "date"), ("camera", "object")]
            )
            tools.search.search, tools.read_camera = web, camera
            tools.dispatch(
                {"offset_ms": 6000, "delegation": {"id": "d1", "target": "client"}}
            )
            await asyncio.wait_for(
                asyncio.gather(web_started.wait(), camera_started.wait()), 1
            )
            await asyncio.sleep(0.04)
            assert len(spoken_updates(tools)) == 1
            assert "internet lookup is still running" in spoken_updates(tools)[0]
            release.set()
            await tools.task
            assert len(spoken_updates(tools)) == 2
            assert tools.counts["progress_sent"] == tools.counts["results_sent"] == 1
        finally:
            release.set()
            await tools.close()

    asyncio.run(scenario())


def test_cancel_drains_running_tools_and_drops_delayed_progress():
    async def scenario():
        tools = make_tools()
        started, drained = asyncio.Event(), asyncio.Event()

        async def web(*args, **kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                drained.set()

        try:
            tools.route = AsyncMock(return_value=[("web", "date")])
            tools.search.search = web
            tools.dispatch(
                {"offset_ms": 6000, "delegation": {"id": "d1", "target": "client"}}
            )
            await asyncio.wait_for(started.wait(), 1)
            tools.caller("u2", 9000, 9500, "Never mind, tell me a joke.")
            await asyncio.gather(tools.task, return_exceptions=True)
            assert drained.is_set() and not spoken_updates(tools)
            assert tools.agent.sink.transcripts.lookup_state == "idle"
        finally:
            await tools.close()

    asyncio.run(scenario())


def test_one_tool_failure_keeps_other_verified_evidence():
    async def scenario():
        tools = make_tools()
        try:
            tools.route = AsyncMock(
                return_value=[("web", "date"), ("camera", "object")]
            )
            tools.search.search = AsyncMock(side_effect=TimeoutError())
            tools.read_camera = AsyncMock(
                return_value=SearchResult("ok", "A red tomato.")
            )
            await tools._run("d1", 6000)
            contents = " ".join(
                call.kwargs["content"] for call in tools.agent.send.await_args_list
            )
            assert "lookup_failed" in contents and "A red tomato." in contents
            assert len(spoken_updates(tools)) == 1
        finally:
            await tools.close()

    asyncio.run(scenario())


def test_backchannel_keeps_lookup_but_continued_correction_cancels_it():
    async def scenario():
        tools = make_tools()
        started, release = asyncio.Event(), asyncio.Event()

        async def web(*args, **kwargs):
            started.set()
            await release.wait()
            return SearchResult("ok", "Verified release date.")

        try:
            tools.route = AsyncMock(return_value=[("web", "date")])
            tools.search.search = web
            tools.dispatch(
                {"offset_ms": 6000, "delegation": {"id": "d1", "target": "client"}}
            )
            await asyncio.wait_for(started.wait(), 1)
            generation = tools.generation
            tools.caller("ack", 8500, 8600, "Mm")
            tools.caller("ack", 8500, 8700, "Mm-hm.")
            assert tools.generation == generation and tools.history[-1]["id"] == "u1"
            release.set()
            await tools.task
            assert tools.counts["results_sent"] == 1

            started.clear()
            release.clear()
            tools.dispatch(
                {"offset_ms": 6000, "delegation": {"id": "d2", "target": "client"}}
            )
            await asyncio.wait_for(started.wait(), 1)
            tools.caller("u2", 9000, 9300, "Mm-hm")
            tools.caller("u2", 9000, 9900, "Mm-hm, actually cancel that.")
            await asyncio.gather(tools.task, return_exceptions=True)
            assert tools.counts["cancelled"] == 1
            assert tools.counts["results_sent"] == 1
        finally:
            release.set()
            await tools.close()

    asyncio.run(scenario())


def test_spoken_lookup_clarification_restarts_pending_delegation_instead_of_losing_reply():
    async def scenario():
        tools = make_tools()
        question = "How many people can use this demo at the same time?"
        tools.history[-1]["text"] = question
        first_started, first_drained = asyncio.Event(), asyncio.Event()
        routes = []

        async def route(context):
            routes.append(context)
            if len(routes) == 1:
                first_started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    first_drained.set()
            return [("docs", "demo simultaneous callers")]

        try:
            tools.route = route
            tools.dispatch(
                {"offset_ms": 6000, "delegation": {"id": "d1", "target": "client"}}
            )
            await asyncio.wait_for(first_started.wait(), 1)
            old = tools.task
            # A new ASR segment after a natural sentence pause, not a new question.
            tools.caller("u2", 7600, 8000, "Check the demo documentation.")
            await asyncio.gather(old, return_exceptions=True)
            await tools.task
            assert first_drained.is_set()
            assert tools.counts["results_sent"] == 1
            assert tools.counts["continuations_restarted"] == 1
            assert (
                routes[-1]["latest_caller_request"]
                == question + " Check the demo documentation."
            )
            assert len(spoken_updates(tools)) == 1
            assert tools.agent.send.await_args.kwargs["delegation_id"] == "d1"
        finally:
            await tools.close()

    asyncio.run(scenario())


def test_partial_polite_continuation_still_cancels_when_stop_arrives():
    async def scenario():
        tools = make_tools()
        entered = asyncio.Event()

        async def route(context):
            entered.set()
            await asyncio.Event().wait()

        try:
            tools.route = route
            tools.dispatch(
                {"offset_ms": 6000, "delegation": {"id": "d1", "target": "client"}}
            )
            await asyncio.wait_for(entered.wait(), 1)
            tools.caller("u2", 7600, 7800, "Please")
            restarted = tools.task
            tools.caller("u2", 7600, 8200, "Please stop looking that up.")
            await asyncio.gather(restarted, return_exceptions=True)
            assert not spoken_updates(tools)
            assert tools.task.cancelled()
            assert tools.active_request is None
        finally:
            await tools.close()

    asyncio.run(scenario())


def test_clarification_keeps_original_deadline_and_later_request_does_not_restart():
    async def scenario():
        tools = make_tools()
        entered = asyncio.Event()

        async def route(context):
            entered.set()
            await asyncio.Event().wait()

        try:
            tools.route = route
            tools.dispatch(
                {"offset_ms": 6000, "delegation": {"id": "d1", "target": "client"}}
            )
            await asyncio.wait_for(entered.wait(), 1)
            deadline = tools.active_request["deadline"]
            tools.caller("u2", 7600, 8000, "Use official sources.")
            assert tools.active_request["deadline"] == deadline
            active = tools.task
            tools.caller("u3", 14000, 15000, "Check the weather instead.")
            await asyncio.gather(active, return_exceptions=True)
            assert tools.active_request is None
            assert tools.counts["continuations_restarted"] == 1
            assert not spoken_updates(tools)
        finally:
            await tools.close()

    asyncio.run(scenario())


def test_fresh_provider_delegation_supersedes_continuation_without_late_result():
    async def scenario():
        tools = make_tools()
        entered, release = asyncio.Event(), asyncio.Event()

        async def route(context):
            entered.set()
            await release.wait()
            return [("docs", "waiting queue")]

        try:
            tools.route = route
            tools.dispatch(
                {"offset_ms": 6000, "delegation": {"id": "d1", "target": "client"}}
            )
            await asyncio.wait_for(entered.wait(), 1)
            tools.caller("u2", 7600, 8000, "Check the documentation.")
            continued = tools.task
            tools.dispatch(
                {"offset_ms": 8000, "delegation": {"id": "d2", "target": "client"}}
            )
            release.set()
            await asyncio.gather(continued, return_exceptions=True)
            await tools.task
            assert tools.counts["results_sent"] == 1
            spoken = [
                call
                for call in tools.agent.send.await_args_list
                if call.args[0] == "session.commentary.append"
            ]
            assert len(spoken) == 1 and spoken[0].kwargs["delegation_id"] == "d2"
        finally:
            release.set()
            await tools.close()

    asyncio.run(scenario())


def test_late_asr_tail_does_not_cancel_an_inflight_lookup():
    async def scenario():
        tools = make_tools()
        entered, release = asyncio.Event(), asyncio.Event()
        question = "How many people can use this demo at the same time?"
        tools.history[-1]["text"] = question

        async def route(context):
            entered.set()
            await release.wait()
            return [("docs", "demo simultaneous callers")]

        try:
            tools.route = route
            tools.dispatch(
                {"offset_ms": 6000, "delegation": {"id": "d1", "target": "client"}}
            )
            await asyncio.wait_for(entered.wait(), 1)
            tools.caller("u2", 7600, 8000, "Check the")
            continued = tools.task
            # The UI finalizes after wall-clock inactivity. A delayed ASR delta
            # can have a new ID while its source audio is still contiguous.
            tools.caller("u3", 9400, 9600, "demo")
            tools.caller("u3", 9400, 10000, "demo documentation.")
            assert tools.task is continued and not continued.cancelling()
            assert (
                tools.history[-1]["text"] == question + " Check the demo documentation."
            )
            release.set()
            await tools.task
            assert tools.counts["results_sent"] == 1
            assert len(spoken_updates(tools)) == 1
        finally:
            release.set()
            await tools.close()

    asyncio.run(scenario())


def test_late_asr_cancellation_cannot_hide_behind_a_fragment_prefix():
    async def scenario():
        tools = make_tools()
        entered = asyncio.Event()

        async def route(context):
            entered.set()
            await asyncio.Event().wait()

        try:
            tools.route = route
            tools.dispatch(
                {"offset_ms": 6000, "delegation": {"id": "d1", "target": "client"}}
            )
            await asyncio.wait_for(entered.wait(), 1)
            tools.caller("u2", 6200, 6400, "Please")
            current = tools.task
            tools.caller("u2", 6200, 6800, "Please stop the search.")
            await asyncio.gather(current, return_exceptions=True)
            assert current.cancelled() and tools.active_request is None
            assert not spoken_updates(tools)
        finally:
            await tools.close()

    asyncio.run(scenario())
