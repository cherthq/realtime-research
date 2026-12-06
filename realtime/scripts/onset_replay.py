"""CPU-only onset scheduling experiment, never a serving configuration.

Reuse the real producer/publisher and the corrected virtual clock. The candidate
prepends at most eight native silent frames at the START of a new response. It
does not shorten model chunks or insert silence into an active response. All
changes live in a private module namespace and fail closed if anchors change.
"""

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import statistics
import tempfile
import types
from unittest.mock import patch

import numpy as np
from PIL import Image

from realtime import continuous
from realtime.contracts import FRAME_SAMPLES, ResponseBuffer
from realtime.scripts import resume_replay as replay
from realtime.streaming import LOOKAHEAD_SAMPLES


def candidate_module():
    source = inspect.getsource(continuous)
    replacements = [
        (
            "    speech_samples: int\n",
            "    speech_samples: int\n    speech_offset: int = 0\n",
        ),
        (
            "and frame * FRAME_SAMPLES < self.speech_samples",
            "and self.speech_offset <= frame * FRAME_SAMPLES < self.speech_offset + self.speech_samples",
        ),
        (
            "def take(self, buffer, *, minimum_speech_samples=0):",
            "def take(self, buffer, *, minimum_speech_samples=0, onset_prefix_samples=0):",
        ),
        (
            "        available = min(count, len(buffer.samples))",
            """        prefix = onset_prefix_samples
        if prefix and (buffer.position != 0 or not buffer.receiving or
                       prefix % FRAME_SAMPLES or not 0 < prefix <= 8 * FRAME_SAMPLES):
            raise ValueError('Only bounded, aligned new-response onset padding is allowed')
        available = min(count - prefix, len(buffer.samples))""",
        ),
        (
            "            count + LOOKAHEAD_SAMPLES, minimum_speech_samples",
            "            count - prefix + LOOKAHEAD_SAMPLES, minimum_speech_samples",
        ),
        (
            "        pcm[:available] = buffer.samples[:available]",
            "        if not available:\n            prefix = 0\n        pcm[prefix:prefix + available] = buffer.samples[:available]",
        ),
        (
            "future = buffer.samples[count : count + LOOKAHEAD_SAMPLES]",
            "future = buffer.samples[available : available + LOOKAHEAD_SAMPLES]",
        ),
        (
            "        return audio, start, available",
            "        return audio, start, available, prefix",
        ),
        (
            "                if w.buffer.receiving and len(w.buffer.samples) < needed:",
            """                prefix = 0
                if (w.buffer.receiving and w.buffer.position == 0 and
                        needed - 8 * FRAME_SAMPLES <= len(w.buffer.samples) < needed):
                    missing = needed - len(w.buffer.samples)
                    prefix = ((missing + FRAME_SAMPLES - 1) // FRAME_SAMPLES) * FRAME_SAMPLES
                    needed -= prefix
                if w.buffer.receiving and len(w.buffer.samples) < needed:""",
        ),
        (
            "                audio, start, speech = self.timeline.take(\n                    w.buffer, minimum_speech_samples=needed\n                )",
            "                audio, start, speech, prefix = self.timeline.take(\n                    w.buffer, minimum_speech_samples=needed, onset_prefix_samples=prefix\n                )",
        ),
        (
            "ContinuousBatch(batch, start, speech)",
            "ContinuousBatch(batch, start, speech, prefix)",
        ),
        (
            "position = item.response_start + offset if speaking else 0",
            "position = item.response_start + offset - item.speech_offset if speaking else 0",
        ),
        (
            "FRAME_SAMPLES, item.speech_samples - offset",
            "FRAME_SAMPLES, item.speech_samples - (offset - item.speech_offset)",
        ),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError(f"Review changed onset experiment anchor: {old[:90]}")
        source = source.replace(old, new)
    module = types.ModuleType("realtime._onset_experiment")
    module.__package__ = "realtime"
    exec(compile(source, "<onset-experiment>", "exec"), module.__dict__)
    return module


def check_timeline(module):
    """Check the actual sample mapping, not only whether a run finishes."""
    timeline = module.ContinuousTimeline()
    timeline.position = 25 * FRAME_SAMPLES
    buffer = ResponseBuffer()
    epoch = buffer.begin("onset")
    samples = np.arange(150000, dtype=np.int16)
    assert buffer.append("onset", epoch, samples[: 32 * FRAME_SAMPLES])
    audio, start, count, prefix = timeline.take(
        buffer, onset_prefix_samples=8 * FRAME_SAMPLES
    )
    assert start == 0 and prefix == 8 * FRAME_SAMPLES and count == 24 * FRAME_SAMPLES
    assert not audio.pcm[:prefix].any()
    assert np.array_equal(audio.pcm[prefix:], samples[:count])
    assert np.array_equal(audio.lookahead, samples[count : count + LOOKAHEAD_SAMPLES])
    batch = module.ContinuousBatch(
        types.SimpleNamespace(audio=audio), start, count, prefix
    )
    assert [i for i in range(32) if batch.speech_at(i, epoch)] == list(range(8, 32))
    assert not any(batch.speech_at(i, epoch + 1) for i in range(32))
    try:
        timeline.take(buffer, onset_prefix_samples=FRAME_SAMPLES)
    except ValueError:
        pass
    else:
        raise AssertionError("Padding inside a response was accepted")
    assert buffer.append("onset", epoch, samples[32 * FRAME_SAMPLES :])
    audio2, start2, count2, prefix2 = timeline.take(buffer)
    assert prefix2 == 0 and start2 == count
    assert np.array_equal(audio2.pcm, samples[count : count + count2])
    return {
        "prefix_frames": 8,
        "native_frames": 32,
        "exact_lookahead": True,
        "next_chunk_contiguous": True,
        "stale_epoch_rejected": True,
    }


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    candidate = candidate_module()
    invariants = check_timeline(candidate)
    # These are a sensitivity sweep, not a claimed measurement of the GPU.
    profiles = {
        "fast": [0.55],
        "medium": [0.8],
        **replay.PROFILES,
        "overloaded": [1.35],
    }
    protocol = {
        "scope": "Synthetic CPU scheduling screen; no GPU, provider or handset quality claim.",
        "candidate": "At most 320 ms silent prefix only on a new response; preserve native geometry and all real PCM.",
        "profiles_seconds": profiles,
        "phases_seconds": [0, 0.32, 0.64, 0.96],
        "acceptance": "All sample/history/cancellation invariants; >=150 ms median onset gain, no case >40 ms later or with more holds.",
        "source_hashes": {
            name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
            for name in [__file__, continuous.__file__, replay.__file__]
        },
    }
    (output / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    cases = [
        dict(profile=p, phase=phase, first_seconds=duration)
        for p in profiles
        for phase in protocol["phases_seconds"]
        for duration in [0.4, 1.2]
    ]
    cases += [
        dict(profile=p, phase=0.32, first_seconds=1.2, mode=mode)
        for p in profiles
        for mode in ["continuous", "transport_stall"]
    ]
    cases += [
        dict(profile=p, phase=0.32, first_seconds=1.2, cancel=True) for p in profiles
    ]
    rows, pairs = [], []
    with (
        tempfile.TemporaryDirectory() as folder,
        patch.object(replay, "PROFILES", profiles),
    ):
        image = Path(folder) / "reference.png"
        Image.new("RGB", (8, 8)).save(image)
        for case in cases:
            control = replay.one(image, arm="control", **case)
            with (
                patch.object(
                    replay, "candidate_runner", lambda: candidate.ContinuousRunner
                ),
                patch.object(
                    candidate,
                    "time",
                    replay.Obj(
                        monotonic=lambda: replay.asyncio.get_running_loop().time()
                    ),
                ),
            ):
                trial = replay.one(image, arm="onset", **case)
            rows.extend([control, trial])
            with (output / "results.jsonl").open("a", encoding="utf-8") as handle:
                for row in [control, trial]:
                    handle.write(json.dumps(row) + "\n")
            delta = [
                round(
                    t["arrival_to_publication_ms"] - c["arrival_to_publication_ms"], 3
                )
                if t["publication"] is not None and c["publication"] is not None
                else None
                for c, t in zip(control["segments"], trial["segments"])
            ]
            pairs.append(
                {
                    **case,
                    "onset_delta_ms": delta,
                    "control_holds": control["held_frames"],
                    "candidate_holds": trial["held_frames"],
                    "control_max_hold_ms": control["max_hold_ms"],
                    "candidate_max_hold_ms": trial["max_hold_ms"],
                }
            )
    failures = [
        i
        for i, row in enumerate(rows)
        if not row["exact_pcm_prefix"]
        or not row["contiguous_offsets"]
        or not row["model_positions_contiguous"]
        or row["pending_speech"]
        or row["old_speech_after_cancel"]
        or (not row["cancel"] and not row["all_speech_delivered"])
    ]
    delta = [
        p["onset_delta_ms"][0] for p in pairs if p["onset_delta_ms"][0] is not None
    ]
    regressions = [
        p
        for p in pairs
        if any(x is not None and x > 40 for x in p["onset_delta_ms"])
        or p["candidate_holds"] > p["control_holds"]
        or p["candidate_max_hold_ms"] > p["control_max_hold_ms"]
    ]
    summary = {
        "scope": protocol["scope"],
        "cases": len(pairs),
        "runs": len(rows),
        "timeline_checks": invariants,
        "invariant_failures": failures,
        "median_onset_delta_ms": statistics.median(delta),
        "regressions": len(regressions),
        "paired_results": pairs,
        "decision": "rejected"
        if failures or regressions or statistics.median(delta) > -150
        else "eligible_for_recorded_arrival_replay",
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "paired_results"}, indent=2
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
