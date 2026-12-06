"""Summarize timing evidence without treating receiver arrival as phone playout."""

import json
import statistics
import sys
from pathlib import Path


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * q
    i = int(pos)
    return values[i] + (values[min(i + 1, len(values) - 1)] - values[i]) * (pos - i)


def summarize(path):
    r = json.loads(path.read_text())
    result = dict(run=path.stem, settings=r["settings"], errors=r["errors"], paths={})
    expected = list(range(1, (r["settings"]["seconds"] * 25 - 101) // 75 + 2))
    if r["settings"].get("interrupt"):
        expected.remove(4)
    for label in ("direct", "relay"):
        valid = [x for x in r["offsets"][label] if "videoLeadMs" in x]
        values = [x["videoLeadMs"] for x in valid]
        frames = r["frames"][label]
        gaps = [b["at"] - a["at"] for a, b in zip(frames, frames[1:])]
        active = [
            f
            for f in frames
            if valid
            and min(x["videoAt"] for x in valid)
            <= f["at"]
            <= max(x["videoAt"] for x in valid)
        ]
        active_gaps = [b["at"] - a["at"] for a, b in zip(active, active[1:])]
        all_rows = [
            row
            for s in r["stats"]
            if s["label"] == label + "-observer"
            for row in s["rows"]
        ]
        audio = [
            row
            for row in all_rows
            if row["type"] == "inboundRtp"
            and row["kind"] == "audio"
            and not row.get("stale")
        ]
        deltas = [a.get("delta", {}) for a in audio]
        buffer = [x["bufferMeanMs"] for x in audio if "bufferMeanMs" in x]
        result["paths"][label] = dict(
            matched=len(valid),
            ambiguous_or_missing=len(r["offsets"][label]) - len(valid),
            missing_expected=sorted(set(expected) - {x["id"] for x in valid}),
            median_video_lead_ms=statistics.median(values) if values else None,
            p95_absolute_ms=percentile([abs(x) for x in values], 0.95),
            first_ms=values[0] if values else None,
            last_ms=values[-1] if values else None,
            range_ms=[min(values), max(values)] if values else None,
            fps=(len(frames) - 1) * 1000 / (frames[-1]["at"] - frames[0]["at"])
            if len(frames) > 1
            else None,
            max_video_gap_ms=max(gaps) if gaps else None,
            active_marker_window=dict(
                fps=(len(active) - 1) * 1000 / (active[-1]["at"] - active[0]["at"])
                if len(active) > 1
                else None,
                max_gap_ms=max(active_gaps) if active_gaps else None,
            ),
            metadata_frames=sum(x["frameId"] is not None for x in frames),
            playback_estimate_reports=sum(
                "estimatedPlayoutTimestamp" in x for x in audio
            ),
            audio_playout_reports=sum(x["type"] == "mediaPlayout" for x in all_rows),
            interval_audio_buffer_ms=dict(
                median=percentile(buffer, 0.5), p95=percentile(buffer, 0.95)
            ),
            recovery={
                k: sum(d[k] for d in deltas if isinstance(d.get(k), (int, float)))
                for k in (
                    "concealedSamples",
                    "removedSamplesForAcceleration",
                    "insertedSamplesForDeceleration",
                )
            },
        )
    direct = {x["id"]: x for x in r["offsets"]["direct"] if "videoLeadMs" in x}
    pairs = [
        (direct[x["id"]], x)
        for x in r["offsets"]["relay"]
        if x["id"] in direct and "videoLeadMs" in x
    ]
    result["extra_relay_ms"] = {
        kind: dict(
            median=percentile([b[kind + "At"] - a[kind + "At"] for a, b in pairs], 0.5),
            p95=percentile([b[kind + "At"] - a[kind + "At"] for a, b in pairs], 0.95),
        )
        for kind in ["audio", "video"]
    }
    if r["settings"].get("interrupt"):
        cut = next(
            (x for x in r["cancellations"] if x["identity"] == "relay-input"), None
        )
        result["cancel"] = dict(received=cut is not None, diagnostics=r["diagnostics"])
        if cut:
            old = [
                f["at"]
                for f in r["frames"]["relay"]
                if f["frameId"]
                and f["frameId"] // 65536 - 1 <= cut["epoch"]
                and f["frameId"] % 65536
            ]
            tone = [
                a["at"]
                for a in r["audioTrace"]["relay"]
                if a["rms"] > 700
                and a["ident"] == 4
                and cut["at"] - 1000 < a["at"] < cut["at"] + 1500
            ]
            result["cancel"].update(
                last_old_speech_video_after_receipt_ms=max(old) - cut["at"]
                if old
                else None,
                last_cancelled_tone_after_receipt_ms=max(tone) - cut["at"]
                if tone
                else None,
            )
    return result


if __name__ == "__main__":
    print(json.dumps([summarize(Path(p)) for p in sys.argv[1:]], indent=2))
