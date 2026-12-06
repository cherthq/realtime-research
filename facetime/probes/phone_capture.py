"""Measure the existing coded flash/tone fixture in a local capture.

No network, model or production mutations. Requires FFmpeg/ffprobe and NumPy.
Offsets are capture audio PTS minus capture video PTS: positive means video leads.
The recording device can introduce its own skew; calibrate before attributing it
to FaceTime. This does not measure meaningful-answer latency or phonetic quality.
"""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import threading

import numpy as np

RATE = 48000
WIDTH, HEIGHT = 512, 384


def command(args):
    return subprocess.check_output(args, timeout=120)


def visual_id(rgb):
    """Decode the existing sync-publish.py fixture after a caller-supplied crop."""
    if rgb.shape != (HEIGHT, WIDTH, 3):
        raise ValueError("Expected normalized 512x384 RGB")
    if np.median(rgb[60:350, 40:470]) < 180:
        return 0
    ident = 0
    for bit in range(8):
        level = float(np.mean(rgb[17:31, 17 + bit * 28 : 31 + bit * 28]))
        if 70 < level < 170:
            return 0  # Ambiguous compression/crop, not a guessed bit.
        if level >= 170:
            ident |= 1 << bit
    return ident


def group_events(rows):
    result = []
    current = None
    for time, ident in rows:
        if not ident:
            current = None
        elif result and current is result[-1] and current["id"] == ident:
            current["end"] = time
            current["observations"] += 1
        else:
            current = dict(id=ident, start=time, end=time, observations=1)
            result.append(current)
    return result


def audio_events(pcm, expected):
    window, hop = 1920, 240  # 40 ms / 5 ms; explicit onset uncertainty below.
    bins = np.array([(400 + i * 100) * window // RATE for i in expected])
    rows = []
    for start in range(0, len(pcm) - window + 1, hop):
        block = pcm[start : start + window].astype(np.float64)
        ident = 0
        if np.mean(block * block) >= 40**2:
            spectrum = np.abs(np.fft.rfft(block * np.hanning(window))) ** 2
            bands = np.array([spectrum[b - 1 : b + 2].sum() for b in bins])
            best = int(np.argmax(bands))
            if bands[best] >= 0.65 * max(float(spectrum.sum()), 1):
                ident = expected[best]
        rows.append(((start + window / 2) / RATE, ident))
    # A short isolated detection is noise, not a marker onset.
    return [x for x in group_events(rows) if x["observations"] >= 3]


def summarize(video, audio, expected, frame_interval_ms):
    matches, missing, ambiguous = [], [], []
    for ident in expected:
        v = [x for x in video if x["id"] == ident]
        a = [x for x in audio if x["id"] == ident]
        if len(v) > 1 or len(a) > 1:
            ambiguous.append(ident)
        elif not v or not a:
            missing.append(ident)
        else:
            matches.append(
                dict(
                    id=ident,
                    video_pts=v[0]["start"],
                    audio_pts=a[0]["start"],
                    video_lead_ms=round((a[0]["start"] - v[0]["start"]) * 1000, 3),
                )
            )
    offsets = [x["video_lead_ms"] for x in matches]
    complete = not missing and not ambiguous and len(matches) == len(expected)
    return dict(
        scope="Offset in this recording, not a native device clock or response-latency measurement.",
        sign="positive: recorded video before recorded audio",
        expected=expected,
        matched=matches,
        missing=missing,
        ambiguous=ambiguous,
        measurement_complete=complete,
        median_video_lead_ms=float(np.median(offsets)) if offsets else None,
        p95_absolute_ms=float(np.percentile(np.abs(offsets), 95))
        if len(offsets) >= 5
        else None,
        uncertainty=dict(
            video_max_frame_interval_ms=frame_interval_ms,
            audio_window_ms=40,
            audio_hop_ms=5,
            recording_device_skew="unknown unless independently calibrated",
        ),
        phone_qualified=False,
    )


def inspect_capture(path, roi, expected, *, mirror=False):
    if (
        not expected
        or expected != sorted(set(expected))
        or any(type(i) is not int or not 1 <= i <= 30 for i in expected)
    ):
        raise ValueError("Expected unique increasing marker IDs between 1 and 30")
    path = Path(path).resolve(strict=True)
    info = json.loads(
        command(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    audio = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    if not video or not audio:
        raise ValueError(
            "A recording with both video and audible marker audio is required"
        )
    duration = float(info["format"].get("duration", 0))
    if not 0 < duration <= 360:
        raise ValueError("Capture duration must be known and at most six minutes")
    x, y, w, h = roi
    if (
        min(x, y) < 0
        or min(w, h) < 32
        or x + w > video["width"]
        or y + h > video["height"]
    ):
        raise ValueError("ROI must fit inside the encoded video dimensions")
    rows = json.loads(
        command(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_frames",
                "-show_entries",
                "frame=best_effort_timestamp_time",
                "-of",
                "json",
                str(path),
            ]
        )
    )["frames"]
    if any("best_effort_timestamp_time" not in f for f in rows):
        raise ValueError("Missing capture video timestamps")
    timestamps = [float(f["best_effort_timestamp_time"]) for f in rows]
    # Captures/remuxes can start at a nonzero common PTS. Remove only that common
    # origin, never independently zero audio/video and hide their true offset.
    origin = (
        min(timestamps[0], float(audio.get("start_time", timestamps[0])))
        if timestamps
        else 0
    )
    timestamps = [pts - origin for pts in timestamps]
    gaps = np.diff(timestamps)
    if len(timestamps) < 2 or not np.all(gaps > 0):
        raise ValueError("Video timestamps must be strictly increasing")
    found = []
    with tempfile.TemporaryDirectory(prefix="chert-capture-") as folder:
        temp = Path(folder)
        # Preserve the recording's timestamps, including a nonzero audio start.
        # async fills timestamp gaps in the capture; this is not network repair.
        pcm = command(
            [
                "ffmpeg",
                "-v",
                "error",
                "-copyts",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-af",
                f"asetpts=PTS-({origin})/TB,aresample=48000:async=1:first_pts=0",
                "-ac",
                "1",
                "-f",
                "s16le",
                "pipe:1",
            ]
        )
        audible = audio_events(np.frombuffer(pcm, dtype="<i2"), expected)
        filters = f"crop={w}:{h}:{x}:{y},scale=512:384"
        if mirror:
            filters += ",hflip"
        with (temp / "decoder.log").open("wb") as log:
            proc = subprocess.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-noautorotate",
                    "-i",
                    str(path),
                    "-map",
                    "0:v:0",
                    "-an",
                    "-vf",
                    filters,
                    "-vsync",
                    "0",
                    "-pix_fmt",
                    "rgb24",
                    "-f",
                    "rawvideo",
                    "pipe:1",
                ],
                stdout=subprocess.PIPE,
                stderr=log,
            )
            timer = threading.Timer(120, proc.kill)
            timer.start()
            try:
                for pts in timestamps:
                    data = proc.stdout.read(WIDTH * HEIGHT * 3)
                    if len(data) != WIDTH * HEIGHT * 3:
                        raise ValueError(
                            "Decoded frame count differs from timestamp count"
                        )
                    frame = np.frombuffer(data, np.uint8).reshape(HEIGHT, WIDTH, 3)
                    found.append((pts, visual_id(frame)))
                if proc.stdout.read(1) or proc.wait(timeout=10):
                    raise ValueError(
                        "Video decode did not match its timestamp manifest"
                    )
            finally:
                timer.cancel()
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                proc.stdout.close()
    result = summarize(group_events(found), audible, expected, float(max(gaps) * 1000))
    result.update(
        roi=list(roi),
        mirrored=mirror,
        capture_seconds=duration,
        common_pts_origin=origin,
        video_events=group_events(found),
        audio_events=audible,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument(
        "--roi",
        required=True,
        help="x,y,width,height of the full marker frame, in encoded pixels",
    )
    parser.add_argument(
        "--markers",
        type=int,
        required=True,
        help="Expected IDs 1..N; 5–30, kept in speech-band frequencies",
    )
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 5 <= args.markers <= 30:
        parser.error("Use 5–30 expected unique markers")
    if args.output.exists():
        parser.error("Choose a new output; existing evidence is never overwritten")
    roi = tuple(map(int, args.roi.split(",")))
    if len(roi) != 4:
        parser.error("ROI requires four integers")
    result = inspect_capture(
        args.capture, roi, list(range(1, args.markers + 1)), mirror=args.mirror
    )
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ["video_events", "audio_events", "matched"]
            },
            indent=2,
        )
    )
    raise SystemExit(0 if result["measurement_complete"] else 2)
