import hashlib
from pathlib import Path

from PIL import Image
import pytest

from realtime.scripts.resume_replay import one


def pair(tmp_path, **kwargs):
    image = tmp_path / "reference.png"
    Image.new("RGB", (8, 8)).save(image)
    source = Path("realtime/continuous.py")
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    rows = [
        one(image, arm=arm, profile="trace_like", phase=0, first_seconds=0.4, **kwargs)
        for arm in ["control", "boundary"]
    ]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    for row in rows:
        assert row["exact_pcm_prefix"]
        assert row["contiguous_offsets"]
        assert row["model_positions_contiguous"]
        assert not row["pending_speech"]
        assert not row["trace"]["dropped_events"]
        for render in row["renders"]:
            if "completed_at" in render:
                assert (
                    render["completed_at"] - render["time"] >= render["duration"] - 1e-8
                )
            else:
                # The fixed 28-second observation deliberately cancels its last
                # idle render; do not count that incomplete job as a timing win.
                assert render is row["renders"][-1]
                assert render["time"] + render["duration"] > 28
    return rows


def test_completed_pause_exposes_the_hold_versus_next_word_tradeoff(tmp_path):
    control, candidate = pair(tmp_path)
    assert control["all_speech_delivered"] and candidate["all_speech_delivered"]
    assert control["max_hold_ms"] > candidate["max_hold_ms"]
    assert (
        candidate["segments"][1]["arrival_to_publication_ms"]
        - control["segments"][1]["arrival_to_publication_ms"]
    ) >= 1000


@pytest.mark.parametrize("mode", ["continuous", "transport_stall"])
def test_no_pause_evidence_does_not_authorize_a_new_listening_chunk(tmp_path, mode):
    control, candidate = pair(tmp_path, mode=mode)
    assert control["all_speech_delivered"] and candidate["all_speech_delivered"]
    assert control["trace"] == candidate["trace"]
    assert control["renders"] == candidate["renders"]


def test_explicit_cut_discards_unplayed_pcm_and_stale_batches(tmp_path):
    for row in pair(tmp_path, cancel=True):
        assert row["received_samples"] < row["expected_samples"]
        assert row["old_speech_after_cancel"] == 0
        assert any(
            event["event"] == "batch_discarded" for event in row["trace"]["events"]
        )
        assert (
            row["max_hold_ms"] > 0
        )  # Dropping obsolete output is not smooth recovery.
