"""Time base for the four immutable motion-reference recordings.

The original diagnostic used the rank of the decoded frame. This works
only on clips where the first video frame and the PCM have the same time
origin. Confirm the separate WAV timeline on the original VM assets.
"""

import json
import subprocess
from fractions import Fraction

import numpy as np

TICKS = (1, 0, 0, 0)


def origin(key):
    prefix, c, who = key.split("-")
    if (
        prefix != "case"
        or c not in ("1", "2", "3", "4")
        or who not in ("call02", "call07")
    ):
        raise ValueError("Unknown motion source")
    return TICKS[int(c) - 1]


def positions(key, values):
    """Index by PCM tick and mark missing frames, without synthetic padding."""
    n = origin(key)
    z = np.asarray(values, dtype=float)
    if n:
        z = np.concatenate([np.full((n, *z.shape[1:]), np.nan), z])[: len(z)]
    return z


def correct(record):
    return dict(record, reference=positions(record["key"], record["reference"]))


def match(pcm, track):
    """Return signed offset of the movie audio in the conditioning PCM."""
    if min(len(pcm), len(track)) < 2 or pcm.ndim != 1 or track.ndim != 1:
        raise ValueError("Expected a pair of mono signals")
    a, b = [x.astype(np.float64) for x in (pcm, track)]
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if not np.isfinite(denom) or denom <= 0:
        raise ValueError("Empty clock signal")
    n = 1 << (len(a) + len(b) - 2).bit_length()
    cross = np.fft.irfft(np.fft.rfft(a, n) * np.fft.rfft(b[::-1], n), n)
    j = int(np.argmax(cross[: len(a) + len(b) - 1]))
    return j - len(b) + 1, float(cross[j] / denom)


def measure(key, file, recorded):
    meta = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-show_entries",
                "packet=pts,stream_index",
                "-of",
                "json",
                str(file),
            ]
        )
    )
    (stream,) = [s for s in meta["streams"] if s["codec_type"] == "video"]
    (audio,) = [s for s in meta["streams"] if s["codec_type"] == "audio"]
    if Fraction(audio["start_time"]) != 0 or Fraction(stream["avg_frame_rate"]) != 25:
        raise ValueError("Unrecognized source timebase")
    pts = sorted(
        p["pts"] * Fraction(stream["time_base"]) * 25
        for p in meta["packets"]
        if p["stream_index"] == stream["index"]
    )
    start = origin(key)
    if pts != list(range(start, 153)):
        raise ValueError("Unverified presentation timeline")
    samples = np.frombuffer(
        subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(file),
                "-map",
                "0:a:0",
                "-ar",
                "48000",
                "-ac",
                "1",
                "-f",
                "s16le",
                "-",
            ]
        ),
        dtype="<i2",
    )
    lag, peak = match(np.fromfile(recorded, dtype="<i2"), samples)
    if lag or peak < 0.9:
        raise ValueError("Conditioning audio origin has changed")
    return {
        "case": key.split("-")[1],
        "video_frames": len(pts),
        "first_ms": 40 * start,
        "audio_samples": len(samples),
        "lag_samples": lag,
        "correlation": peak,
    }


def main():
    from inputs import ASSETS, ROOT, cases

    count = 0
    with (ROOT / "clock.jsonl").open("x") as stream:
        for row in cases()[::2]:
            asset = ASSETS / "continuous" / row["source"]
            values = measure(
                row["key"], asset / "reference.mp4", asset / "recorded.pcm"
            )
            print(json.dumps(values, allow_nan=False), file=stream)
            count += 1
    (ROOT / "complete.json").write_text(json.dumps({"clocks": count}))


if __name__ == "__main__":
    main()
