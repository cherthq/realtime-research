from realtime.transcripts import TranscriptLedger


def test_facetime_context_is_publication_bounded_without_fake_browser_receipt():
    ledger = TranscriptLedger()
    ledger.begin("a", 2)
    ledger.cue("a", 4800, "I saw a tomato.")
    ledger.cue("a", 48000, "I saw a tomato. Try slicing it.")
    assert ledger.delivery_context() == []
    ledger.published(2, 24000)
    assert ledger.delivery_context() == [
        dict(text="I saw a tomato.", delivery="server_published_not_confirmed_heard")
    ]
    assert not ledger.rows["assistant:a"]["text"]
    assert not ledger.snapshot()["utterances"][0]["text"]
    ledger.advance(2, 24000)
    assert ledger.delivery_context()[0]["delivery"] == "client_playback_confirmed"
    ledger.interrupt(2, 24000)
    ledger.published(2, 96000)
    assert ledger.delivery_context()[0]["text"] == "I saw a tomato."


def test_late_transcript_uses_published_boundary_but_cancelled_tail_never_returns():
    ledger = TranscriptLedger()
    ledger.begin("a", 2)
    ledger.published(2, 24000)
    ledger.cue("a", 20000, "The earlier words.")
    assert ledger.delivery_context()[0]["text"] == "The earlier words."
    ledger.interrupt(2, 0)
    ledger.cue("a", 20000, "Do not remember this cancelled reply.")
    assert ledger.delivery_context() == []
