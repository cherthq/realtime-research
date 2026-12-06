import asyncio
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from gpt_live_trial.speech_onset import SpeechOnsetShadow
from gpt_live_trial.output_recovery import OutputRecovery
from gpt_live_trial.agent import LiveAgent
from gpt_live_trial.test_agent import Sink, block


def test_short_sounds_do_not_trigger_shadow_and_sustained_speech_is_observed_once():
    # Controlled detector decisions test the controller, not VAD accuracy.
    decisions = iter(
        [False] * 10 + [True] * 3 + [False] * 10 + [True] * 20 + [False] * 10
    )
    shadow = SpeechOnsetShadow(SimpleNamespace(is_speech=lambda *_: next(decisions)))
    for _ in range(53):
        shadow.feed(bytes(1920), output_active=True)
    assert len(shadow.events) == 1
    event = shadow.events[0]
    assert event["detected_input_ms"] - event["input_start_ms"] == 160
    assert event["action"] == "observe_only" and not event["echo_checked"]
    assert shadow.snapshot()["mode"] == "shadow_no_playback_control"


def test_fragmented_input_keeps_its_sample_clock_and_overload_is_explicit():
    shadow = SpeechOnsetShadow(SimpleNamespace(is_speech=lambda *_: False))
    shadow.feed(bytes(1000), output_active=False)
    shadow.feed(bytes(920), output_active=False)
    assert shadow.samples == 960 and not shadow.remainder
    shadow.feed(bytes(96002), output_active=False)
    assert shadow.overload_samples == 48001
    assert shadow.samples == 48961
    with pytest.raises(ValueError):
        shadow.feed(b"x", output_active=False)


def test_actual_webrtc_detector_keeps_pure_silence_quiet():
    shadow = SpeechOnsetShadow()
    for _ in range(100):
        shadow.feed(bytes(1920), output_active=True)
    assert not shadow.events and shadow.frames == 100


def test_recovery_timeout_never_authorizes_resumption():
    now = [0.0]
    recovery = OutputRecovery(clock=lambda: now[0])
    recovery.begin()
    now[0] = 4.9
    assert not recovery.poll()
    now[0] = 5
    assert recovery.poll()
    state = recovery.snapshot()
    assert state["pending"] and not state["resume_verified"]
    assert state["reason"] == "output_boundary_timeout"


def test_legacy_release_is_not_mislabeled_as_a_verified_provider_boundary():
    recovery = OutputRecovery()
    recovery.begin()
    recovery.legacy_quiet_release()
    state = recovery.snapshot()
    assert not state["pending"] and not state["resume_verified"]
    assert state["reason"] == "legacy_quiet_gap_release_unverified"


def test_repeated_cut_cannot_reopen_old_audio_or_extend_recovery_deadline():
    async def scenario():
        now = [0.0]
        sink = Sink()
        agent = LiveAgent(None, sink)
        agent.output_recovery = OutputRecovery(clock=lambda: now[0])
        await agent._audio(block(True))
        await agent._cut()
        now[0] = 4.9
        await agent._cut()
        await agent._audio(block(True))
        assert agent.muting and sink.begins == 1
        assert agent.output_recovery.sequence == 1
        now[0] = 5.0
        # A late quiet gap cannot authorize resumption after expiry either.
        await agent._audio(block(False, 200))
        await agent._audio(block(True))
        assert agent.failure and agent.muting and sink.begins == 1
        assert agent.output_recovery.reason == "output_boundary_timeout"
        await asyncio.gather(*agent.tasks)
        assert not sink.response_active and sink.status == "error"
        await agent.close()

    asyncio.run(scenario())


def test_watchdog_fails_visibly_without_any_more_provider_packets():
    async def scenario():
        now = [0.0]
        sink = Sink()
        agent = LiveAgent(None, sink)
        agent.output_recovery = OutputRecovery(clock=lambda: now[0])
        await agent._audio(block(True))
        await agent._cut()
        now[0] = 6.0
        watchdog = asyncio.create_task(agent._watch_output_recovery())
        agent.tasks.append(watchdog)
        await asyncio.wait_for(watchdog, 0.5)
        assert "reconnect" in agent.failure
        await asyncio.gather(*agent.tasks)
        assert not sink.response_active and agent.muting
        await agent.close()

    asyncio.run(scenario())


def test_released_recovery_does_not_expire_against_the_next_reply():
    async def scenario():
        now = [0.0]
        sink = Sink()
        agent = LiveAgent(None, sink)
        agent.output_recovery = OutputRecovery(clock=lambda: now[0])
        await agent._audio(block(True))
        await agent._cut()
        now[0] = 1.0
        await agent._audio(block(False, 200))
        now[0] = 6.0
        await agent._audio(block(True))
        assert sink.begins == 2 and not agent.failure and not agent.muting
        assert agent._check_output_recovery()
        assert not agent.output_recovery.snapshot()["resume_verified"]
        await agent.close()

    asyncio.run(scenario())


def test_shadow_observation_never_alters_microphone_bytes_or_cancels_output():
    async def scenario():
        sink = Sink()
        agent = LiveAgent(None, sink)
        agent.speech_onset_shadow = SpeechOnsetShadow(
            SimpleNamespace(is_speech=lambda *_: True)
        )
        await agent._audio(block(True))
        pcm = bytes(1920)
        for _ in range(10):
            agent.microphone(pcm)
            assert agent.input.get_nowait() is pcm
        assert len(agent.speech_onset_shadow.events) == 1
        assert sink.cuts == 0 and sink.response_active
        # Observer failure disables observation only, never the live input route.
        agent.speech_onset_shadow.feed = Mock(side_effect=ValueError("test"))
        agent.microphone(pcm)
        agent.microphone(pcm)
        assert [agent.input.get_nowait(), agent.input.get_nowait()] == [pcm, pcm]
        assert agent.speech_onset_shadow.feed.call_count == 1
        assert agent.speech_onset_error == "ValueError" and not agent.failure
        assert sink.cuts == 0
        await agent.close()

    asyncio.run(scenario())


def test_optional_probes_are_disabled_by_default_and_call_local():
    first = LiveAgent(None, Sink())
    second = LiveAgent(
        SimpleNamespace(gpt_live_vad_shadow=True, gpt_live_bound_output_recovery=True),
        Sink(),
    )
    assert first.speech_onset_shadow is first.output_recovery is None
    assert second.speech_onset_shadow is not None and second.output_recovery is not None
    second.output_recovery.begin()
    assert first.diagnostics()["output_recovery"] == {"enabled": False}


def test_repeated_cut_guard_also_works_without_experimental_features():
    async def scenario():
        sink = Sink()
        agent = LiveAgent(None, sink)
        await agent._audio(block(True))
        await agent._cut()
        await agent._cut()
        await agent._audio(block(True))
        assert agent.muting and sink.begins == 1
        await agent.close()

    asyncio.run(scenario())
