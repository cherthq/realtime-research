"""Bounded offline CPU cost probe. No speech recognition or intent accuracy claim."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np

from gpt_live_trial.speech_onset import SpeechOnsetShadow
from realtime.audio import PCMResampler


def run(pcm_path, sample_rate, repeats):
    size = pcm_path.stat().st_size
    if size == 0 or size % 2 or size > sample_rate * 2 * 60:
        raise ValueError("Use complete PCM16 mono samples, at most 60 seconds")
    original = pcm_path.read_bytes()
    pcm = (
        PCMResampler(sample_rate, 48000).push(original).tobytes()
        if sample_rate != 48000
        else original
    )
    feed_ms, events, stats = [], [], []
    for _ in range(repeats):
        observer = SpeechOnsetShadow()
        for start in range(0, len(pcm), observer.BYTES):
            begin = time.perf_counter_ns()
            observer.feed(pcm[start : start + observer.BYTES], output_active=True)
            feed_ms.append((time.perf_counter_ns() - begin) / 1e6)
        events.append(list(observer.events))
        stats.append(observer.snapshot())
    quiet = SpeechOnsetShadow()
    for _ in range(250):
        quiet.feed(bytes(1920), output_active=False)
    return {
        "scope": "Offline CPU shadow observation only; no gating, ASR, echo or intent validation",
        "platform": platform.platform(),
        "pcm_sha256": hashlib.sha256(original).hexdigest(),
        "source_seconds": size / (sample_rate * 2),
        "repeats": repeats,
        "feed_calls": len(feed_ms),
        "feed_mean_ms": float(np.mean(feed_ms)),
        "feed_p95_ms": float(np.percentile(feed_ms, 95)),
        "feed_max_ms": max(feed_ms),
        "onset_counts": [len(e) for e in events],
        "first_run_events": events[0],
        "first_run_observer": stats[0],
        "pure_silence_events": len(quiet.events),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pcm", type=Path, required=True)
    parser.add_argument(
        "--sample-rate", type=int, choices=(24000, 48000), required=True
    )
    parser.add_argument("--repeats", type=int, choices=range(1, 21), default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Never replace earlier evidence.
    with args.output.open("x", encoding="utf-8") as handle:
        result = run(args.pcm, args.sample_rate, args.repeats)
        json.dump(result, handle, indent=2)
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in {"first_run_events", "first_run_observer"}
            }
        )
    )
