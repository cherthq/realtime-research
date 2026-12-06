import shutil
import subprocess
import wave

import numpy as np
from PIL import Image
import pytest

from facetime.probes.phone_capture import (
    audio_events,
    visual_id,
    summarize,
    inspect_capture,
)


def marker(ident):
    image = np.zeros((384, 512, 3), np.uint8)
    if ident:
        image[:] = 255
        for bit in range(8):
            image[12:36, 12 + bit * 28 : 36 + bit * 28] = (
                255 if ident & (1 << bit) else 0
            )
    return image


def audio(ids, offset=0, seconds=4.5):
    pcm = np.zeros(round(seconds * 48000), dtype="<i2")
    for ident in ids:
        start = round((0.5 + (ident - 1) * 0.75 + offset) * 48000)
        length = round(0.25 * 48000)
        t = np.arange(length) / 48000
        pcm[start : start + length] = (
            5000 * np.sin(2 * np.pi * (400 + ident * 100) * t)
        ).astype("<i2")
    return pcm


def video_events(ids):
    return [
        dict(
            id=i, start=0.5 + (i - 1) * 0.75, end=0.75 + (i - 1) * 0.75, observations=6
        )
        for i in ids
    ]


def test_visible_binary_id_survives_limited_color_range_and_rejects_unknown_bits():
    for ident in (1, 5, 18, 30, 255):
        image = marker(ident)
        assert visual_id(image) == ident
        assert visual_id(np.where(image > 0, 230, 20).astype(np.uint8)) == ident
    assert visual_id(marker(0)) == 0
    uncertain = marker(5)
    uncertain[12:36, 12:36] = 128
    assert visual_id(uncertain) == 0


@pytest.mark.parametrize("offset", [-0.25, 0, 0.25])
def test_tone_offset_sign_and_missing_marker_gate(offset):
    ids = list(range(1, 6))
    heard = audio_events(audio(ids, offset), ids)
    result = summarize(video_events(ids), heard, ids, 1000 / 24)
    assert result["measurement_complete"]
    assert abs(result["median_video_lead_ms"] - offset * 1000) <= 25
    assert result["phone_qualified"] is False
    missing = summarize(video_events(ids), heard[:-1], ids, 1000 / 24)
    assert not missing["measurement_complete"] and missing["missing"] == [5]
    duplicate = summarize(video_events(ids) + video_events([1]), heard, ids, 1000 / 24)
    assert not duplicate["measurement_complete"] and duplicate["ambiguous"] == [1]


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required"
)
@pytest.mark.parametrize("offset", [-0.25, 0.25])
@pytest.mark.parametrize("origin", [0, 12])
def test_compressed_capture_preserves_nonzero_audio_pts_and_crop(
    tmp_path, offset, origin
):
    # A small lossy, letterboxed recording tests actual demux/PTS, not just arrays.
    raw = tmp_path / "video.rgb"
    with raw.open("wb") as out:
        for index in range(108):
            now = index / 24
            ident = next(
                (
                    i
                    for i in range(1, 6)
                    if 0.5 + (i - 1) * 0.75 <= now < 0.75 + (i - 1) * 0.75
                ),
                0,
            )
            small = np.asarray(
                Image.fromarray(marker(ident)).resize(
                    (128, 96), Image.Resampling.NEAREST
                )
            )
            canvas = np.full((120, 160, 3), 32, np.uint8)
            canvas[12:108, 16:144] = small
            out.write(canvas.tobytes())
    wav = tmp_path / "tones.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(audio(range(1, 6)).tobytes())
    movie = tmp_path / "capture.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            "160x120",
            "-framerate",
            "24",
            "-i",
            str(raw),
            "-itsoffset",
            str(offset),
            "-i",
            str(wav),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "27",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-output_ts_offset",
            str(origin),
            str(movie),
        ],
        check=True,
        timeout=60,
    )
    result = inspect_capture(movie, (16, 12, 128, 96), list(range(1, 6)))
    assert result["measurement_complete"], result
    assert abs(result["median_video_lead_ms"] - offset * 1000) <= 35, result
    assert len(result["matched"]) == 5
