"""Summarize an existing ended-call report without copying speech or credentials.

No network requests, model calls, service changes or inference. This cannot
qualify handset picture quality or physical audio timing from server counters.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path


NUMERIC_FIELDS = (
    "elapsed_seconds",
    "generated_frames",
    "held_frames",
    "max_consecutive_hold_ms",
    "speech_underflow_frames",
    "pending_audio_seconds",
    "decoded_batch_queue",
    "audio_queue_ms",
    "model_generation_fps",
    "gpu_roundtrip_fps",
    "interruptions",
    "server_cancel_ms",
    "first_media_ms",
)
TIMING_FIELDS = (
    "first_audio_to_gpu_request_ms",
    "first_chunk_roundtrip_ms",
    "decoded_to_publish_ms",
)
MANUAL_CHECKS = (
    "Portrait framing and eye/mouth detail on the phone",
    "Complete relevant answers and useful-answer latency on the phone",
    "Old voice and mouth stop after interruption; replacement answer is complete",
    "Camera object change and camera-off behavior",
    "Document/web lookup answers and cancellation",
    "Identity, colour, clothing and brightness throughout the full call",
    "Weak-network continuity and recovery",
)


def number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(value) and value >= 0:
            return value
    return None


def summarize(report: dict) -> dict:
    metrics = report.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("Expected an ended-call report with metrics")
    data = {key: number(metrics.get(key)) for key in NUMERIC_FIELDS}
    timing = metrics.get("avatar_timing")
    timing = timing if isinstance(timing, dict) else {}
    voice = metrics.get("voice_diagnostics")
    voice = voice if isinstance(voice, dict) else {}
    issues = []
    for field, description in (
        ("held_frames", "Server repeated generated frames while waiting"),
        ("speech_underflow_frames", "Speech playback had no fresh frame available"),
    ):
        if data[field] is not None and data[field] > 0:
            issues.append(description)
    if metrics.get("error"):
        issues.append("Worker reported an error; inspect the private source report")
    if metrics.get("cleanup_error"):
        issues.append("Cleanup reported an error; inspect the private source report")
    if voice.get("failed"):
        issues.append("Voice provider reported a failure; inspect private diagnostics")
    if data["pending_audio_seconds"] is not None and data["pending_audio_seconds"] > 0:
        issues.append(
            "Audio was still pending at the final snapshot; check hangup timing"
        )
    ended = metrics.get("state") == "ended"
    if not ended:
        issues.append("Not an ended-call snapshot")
    return {
        "schema_version": 1,
        "scope": "Server-side counters only; not phone playback or visual qualification",
        "ended_snapshot": ended,
        "metrics": data,
        "last_response_stage_ms": {
            key: number(timing.get(key)) for key in TIMING_FIELDS
        },
        "observed_issues": issues,
        "missing_metrics": [key for key, value in data.items() if value is None],
        "manual_checks_pending": list(MANUAL_CHECKS),
        "release_accepted": False,
        "notes": [
            "An empty issue list is not a passing call; unknown measurements stay null.",
            "Stage timings describe the last stored response, not a median or p95.",
            "server_cancel_ms is the cancellation operation, not time until the phone goes silent.",
            "No phone FPS is inferred from the server's transport_fps counter.",
            "Final metrics are captured before cleanup; inspect host readiness separately.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Exact ended-call report.json")
    parser.add_argument(
        "--output", type=Path, help="New private JSON file; never overwrite"
    )
    args = parser.parse_args()
    raw = args.report.read_bytes()
    result = summarize(json.loads(raw))
    result["source_sha256"] = hashlib.sha256(raw).hexdigest()
    result["summarized_at"] = datetime.now(timezone.utc).isoformat()
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
