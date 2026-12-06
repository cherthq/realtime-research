import numpy as np
import pytest

from realtime.pcm_timeline import ReceivedPCMTimeline, SamplePresentationClock
from realtime.contracts import FRAME_SAMPLES
from realtime.streaming import LOOKAHEAD_SAMPLES


@pytest.mark.parametrize("pause_ms", [200, 450, 800, 1500, 12000])
def test_received_silence_is_preserved_exactly_without_segment_end(pause_ms):
    rng = np.random.default_rng(72)
    source = np.concatenate(
        [
            rng.integers(-7000, 7000, 48000, dtype=np.int16),
            np.zeros(pause_ms * 48, np.int16),
            rng.integers(-7000, 7000, 86011, dtype=np.int16),
        ]
    )
    q = ReceivedPCMTimeline()
    q.bind(1, 0)
    windows = []
    for start in range(0, len(source), 960):
        q.append(1, start, source[start : start + 960])
        while (window := q.take()) is not None:
            assert window.terminal_padding == 0
            windows.append(window)
    q.end(1)
    while (window := q.take()) is not None:
        windows.append(window)
    restored = np.concatenate([w.audio.pcm[: w.audio.valid_samples] for w in windows])
    np.testing.assert_array_equal(restored, source)
    assert all(b.source_start == a.source_end for a, b in zip(windows, windows[1:]))
    assert all(
        b.audio.sample_start == a.audio.sample_start + len(a.audio.pcm)
        for a, b in zip(windows, windows[1:])
    )
    assert sum(w.terminal_padding > 0 for w in windows) <= 1


def test_missing_samples_never_become_silence_or_advance_model_history():
    q = ReceivedPCMTimeline()
    q.bind(2, 0)
    q.append(2, 0, np.ones(48000 + LOOKAHEAD_SAMPLES - 1, np.int16))
    for _ in range(40):
        assert q.take() is None
        assert q.model_position == 0
    with pytest.raises(ValueError, match="Missing"):
        q.append(2, q.received_position + 1, np.zeros(1, np.int16))
    q.append(2, q.received_position, np.ones(1, np.int16))
    assert q.take().audio.valid_samples == 48000


def test_lookahead_remains_future_pcm_and_is_not_consumed_twice():
    q = ReceivedPCMTimeline()
    q.bind(1, 0)
    pcm = np.arange(100000, dtype=np.int16)
    q.append(1, 0, pcm)
    a = q.take()
    np.testing.assert_array_equal(
        a.audio.lookahead, pcm[48000 : 48000 + LOOKAHEAD_SAMPLES]
    )
    q.end(1)
    b = q.take()
    np.testing.assert_array_equal(b.audio.pcm[: b.audio.valid_samples], pcm[48000:])


def test_cancel_does_not_reset_model_history_or_admit_late_epoch():
    q = ReceivedPCMTimeline()
    q.bind(1, 0)
    q.append(1, 0, np.ones(96000, np.int16))
    q.take()
    assert q.cancel() == 48000
    assert q.model_position == 48000
    assert not q.append(1, 96000, np.ones(960, np.int16))
    assert not q.end(1)
    assert q.take() is None
    q.bind(2, 96000)
    q.append(2, 96000, np.full(96000, 72, np.int16))
    w = q.take()
    assert w.source_start == 96000 and w.audio.sample_start == 48000
    assert len(w.audio.pcm) == 32 * FRAME_SAMPLES


def test_overflow_and_duplicate_samples_are_explicit():
    q = ReceivedPCMTimeline(capacity_seconds=2)
    q.bind(1, 0)
    q.append(1, 0, np.zeros(96000, np.int16))
    with pytest.raises(BufferError):
        q.append(1, 96000, np.zeros(1, np.int16))
    with pytest.raises(ValueError):
        q.append(1, 0, np.zeros(1, np.int16))
    assert q.pending_samples == 96000


def test_clock_records_stall_instead_of_hiding_it_with_new_origin():
    q = ReceivedPCMTimeline()
    q.bind(1, 0)
    q.append(1, 0, np.ones(48000 * 3, np.int16))
    clock = SamplePresentationClock(10)
    a, b = q.take(), q.take()
    assert clock.accept(a, 9.9) == (10, 0)
    due, late = clock.accept(b, 11.25)
    assert due == 11 and late == 0.25
    assert clock.origin == 10 and clock.late_windows == 1
    assert clock.maximum_lateness == 0.25


def test_activity_does_not_remove_quiet_pcm():
    q = ReceivedPCMTimeline()
    q.bind(1, 0)
    q.append(1, 0, np.zeros(96000, np.int16))
    w = q.take()
    assert not any(w.voiced_frames)
    assert w.audio.valid_samples == 48000
    assert w.source_end == 48000


def test_rebind_requires_explicit_end_and_complete_drain_or_cancellation():
    q = ReceivedPCMTimeline()
    q.bind(1, 0)
    q.append(1, 0, np.ones(1000, np.int16))
    q.end(1)
    with pytest.raises(ValueError):
        q.bind(2, 1000)
    q.take()
    q.bind(2, 1000)
    assert q.model_position == 48000 and q.source_position == 1000
    with pytest.raises(ValueError):
        q.bind(3, 1000)
