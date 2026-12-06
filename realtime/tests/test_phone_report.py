import json
from pathlib import Path
import subprocess
import sys

import pytest

from realtime.scripts.phone_report import summarize


def test_private_call_details_are_not_copied_and_issues_are_not_hidden():
    result = summarize(
        {
            "session_id": "private-session",
            "voice_selection": {"token": "secret"},
            "transcript": "private words",
            "metrics": {
                "state": "ended",
                "held_frames": 10,
                "speech_underflow_frames": 3,
                "max_consecutive_hold_ms": 400,
                "error": "private bearer secret",
                "camera_frame": "private image",
                "voice_diagnostics": {
                    "failed": True,
                    "provider_key": "secret",
                    "prompt": "private prompt",
                },
                "transport_fps": 25,
                "server_cancel_ms": 4.2,
                "avatar_timing": {
                    "first_chunk_roundtrip_ms": 1000,
                    "secret": "private",
                },
            },
        }
    )
    output = json.dumps(result)
    assert "private-session" not in output and "private words" not in output
    assert "private bearer" not in output and "private image" not in output
    assert '"secret"' not in output and "private prompt" not in output
    assert len(result["observed_issues"]) == 4
    assert result["metrics"]["held_frames"] == 10
    assert result["last_response_stage_ms"]["first_chunk_roundtrip_ms"] == 1000
    assert "transport_fps" not in result["metrics"]
    assert not result["release_accepted"] and result["manual_checks_pending"]


def test_missing_or_invalid_data_never_becomes_zero_or_a_pass():
    result = summarize(
        {
            "metrics": {
                "held_frames": False,
                "server_cancel_ms": "5",
                "first_media_ms": float("nan"),
                "elapsed_seconds": -1,
                "voice_diagnostics": None,
                "avatar_timing": None,
            }
        }
    )
    assert all(value is None for value in result["metrics"].values())
    assert not result["ended_snapshot"]
    assert "Not an ended-call snapshot" in result["observed_issues"]
    assert len(result["missing_metrics"]) == len(result["metrics"])
    json.dumps(result, allow_nan=False)
    assert not result["release_accepted"]


def test_clean_server_counters_do_not_qualify_handset_or_visual_quality():
    result = summarize(
        {
            "metrics": {
                "state": "ended",
                "held_frames": 0,
                "speech_underflow_frames": 0,
                "pending_audio_seconds": 0,
            }
        }
    )
    assert result["ended_snapshot"] and not result["observed_issues"]
    assert result["manual_checks_pending"] and not result["release_accepted"]
    with pytest.raises(ValueError):
        summarize({})


def test_cli_preserves_existing_results_and_hashes_the_input(tmp_path):
    import hashlib

    source = tmp_path / "report.json"
    source.write_text(
        json.dumps(
            {
                "metrics": {"state": "ended", "held_frames": 2},
                "transcript": "do not copy this conversation",
            }
        )
    )
    output = tmp_path / "review.json"
    command = [
        sys.executable,
        "-m",
        "realtime.scripts.phone_report",
        str(source),
        "--output",
        str(output),
    ]
    result = subprocess.run(
        command,
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(output.read_text())
    assert summary["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert "do not copy" not in output.read_text() + result.stdout
    saved = output.read_bytes()
    result = subprocess.run(
        command,
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0 and output.read_bytes() == saved
