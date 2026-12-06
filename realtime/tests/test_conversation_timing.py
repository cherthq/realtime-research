from realtime.conversation_timing import ConversationTiming


def test_sample_endpoint_mapping_stages_and_greeting_separation():
    now = [1.0]
    trace = ConversationTiming(lambda: now[0])
    trace.microphone(960)
    now[0] = 1.1
    trace.uplink(480)
    now[0] = 1.5
    trace.caller(10)
    now[0] = 2.0
    trace.response(1)
    now[0] = 4.0
    trace.published(1, 2.8, 3.6)
    now[0] = 5.0
    trace.published(1, 2.8, 3.6)
    row = trace.snapshot()["turns"][0]
    assert row["recognized_endpoint_to_paired_publication_ms"] == 3010
    assert row["input_queue_to_provider_ms"] == 100
    assert row["first_chunk_render_ms"] == 800
    assert row["decoded_to_paired_publication_ms"] == 400
    trace.response(2, greeting=True)
    assert (
        trace.snapshot()["turns"][1]["recognized_endpoint_to_paired_publication_ms"]
        is None
    )


def test_no_receipts_never_manufacture_network_or_phone_latency():
    trace = ConversationTiming()
    trace.caller(1000)
    trace.response(1)
    trace.published(1)
    row = trace.snapshot()["turns"][0]
    assert row["recognized_endpoint_to_paired_publication_ms"] is None
    assert row["input_queue_to_provider_ms"] is None


def test_late_asr_replaces_old_question_and_does_not_reuse_it():
    for late in (False, True):
        now = [0.0]
        trace = ConversationTiming(lambda: now[0])
        for i in range(1, 201):
            now[0] = i * 0.02
            trace.microphone(960)
            trace.uplink(i * 480)
        trace.caller(1000, utterance_id="old", start_ms=0)
        if not late:
            trace.caller(4000, utterance_id="new", start_ms=3000)
        now[0] = 5
        trace.response(1, received_at=4.5)
        if late:
            trace.caller(4000, utterance_id="new", start_ms=3000)
        now[0] = 6
        trace.published(1)
        trace.response(2)
        rows = trace.snapshot()["turns"]
        assert rows[0]["recognized_endpoint_to_paired_publication_ms"] == 2000
        assert rows[0]["caller_id"] == "new"
        assert rows[0]["provider_audio_to_admission_ms"] == 500
        assert rows[1]["caller_id"] is None
        trace.caller(3500, utterance_id="new", start_ms=3000)  # stale partial
        assert trace.snapshot()["turns"][0]["caller_id"] == "new"


def test_output_overlapping_a_new_question_does_not_borrow_previous_endpoint():
    now = [0]
    trace = ConversationTiming(lambda: now[0])
    for i in range(1, 201):
        now[0] = i * 0.02
        trace.microphone(960)
        trace.uplink(i * 480)
    trace.caller(1000, utterance_id="old", start_ms=0)
    trace.response(1, received_at=3.5)
    trace.caller(4000, utterance_id="overlap", start_ms=3000)
    assert trace.snapshot()["turns"][0]["caller_id"] is None


def test_evicted_packet_history_is_unknown_not_extrapolated_backwards():
    trace = ConversationTiming()
    for i in range(3002):
        trace.microphone(960)
        trace.uplink((i + 1) * 480)
    assert trace.locate(trace.receive, 1) is None
    assert trace.locate(trace.sent, 1) is None
