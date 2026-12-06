from realtime.continuous_trace import ContinuousTrace


def test_trace_is_bounded_and_does_not_retain_text_media_or_nonfinite_values():
    now = [10.0]
    trace = ContinuousTrace(clock=lambda: now[0], capacity=2)
    trace.add("unknown", epoch=99)
    trace.add("hold_started", epoch=1, text="private", pcm=b"audio")
    now[0] += 0.25
    trace.add(
        "generation_completed",
        audio_sample=48000,
        duration_ms=float("inf"),
        available=True,
        response_sample="not numeric",
        token="private",
    )
    now[0] += 0.125
    trace.add(
        "hold_finished",
        held_frames=3,
        duration_ms=125.12345,
        speech_samples=float("nan"),
    )
    report = trace.snapshot()
    assert report["dropped_events"] == 1
    assert report["events"] == [
        {
            "event": "generation_completed",
            "elapsed_ms": 250.0,
            "audio_sample": 48000,
            "available": True,
        },
        {
            "event": "hold_finished",
            "elapsed_ms": 375.0,
            "held_frames": 3,
            "duration_ms": 125.123,
        },
    ]
    report["events"][0]["audio_sample"] = 0
    report["events"].clear()
    assert trace.snapshot()["events"][0]["audio_sample"] == 48000


def test_trace_is_inert_when_disabled():
    trace = ContinuousTrace(enabled=False)
    trace.add("cancel_requested", epoch=2, counted=True)
    assert trace.total == 0 and trace.snapshot()["events"] == []
