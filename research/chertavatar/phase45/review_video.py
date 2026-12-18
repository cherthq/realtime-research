"""Write private, non-interpolated comparison clips on the known source clock."""

import hashlib
import json
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from .horizon import CHECKS, FPS, TICKS, count, sample


def windows():
    for t in (0, *CHECKS):
        first, last = (0, 4) if not t else (count(t) - 5, count(t))
        start = first * TICKS
        end = last * TICKS
        # Held frame before this excerpt may be unavailable. Start from the
        # first retained picture, moving the sound by exactly the same amount.
        start += int((89 + start) % FPS == 24)
        ticks = np.arange(start, end)
        yield t, first, last, ticks, ticks - ((89 + ticks) % FPS == 24)


def raw(seq, i):
    series, folder = seq
    rgb = np.load(folder / f"sample-{i}.npy", allow_pickle=False)
    if (
        rgb.shape != (TICKS, 384, 512, 3)
        or rgb.dtype != np.uint8
        or not np.array_equal(sample(i, len(series)), np.arange(TICKS))
        or hashlib.sha256(rgb.tobytes()).hexdigest() != series[i]["sampled"]
    ):
        raise ValueError("Incomplete or wrong full rate segment")
    return rgb


def movies(a, b, p, out):
    from .horizon import audio
    from .sequence import FS

    src = audio(p["blocks"])
    if hashlib.sha256(src.tobytes()).hexdigest() != p["pcm"] or FS * FPS != 48000:
        raise ValueError("Different audio clock")
    for t, first, last, ticks, indices in windows():
        target = out / f"{a[1].name}-t{t}.mp4"
        pcm = src[ticks[0] * FS : (ticks[-1] + 1) * FS]
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            wav = Path(tmp) / "sound.wav"
            with wave.open(str(wav), "wb") as f:
                f.setparams((1, 2, 48000, 0, "NONE", "NONE"))
                f.writeframes(pcm.astype("<i2", copy=False).tobytes())
            cmd = [
                "ffmpeg",
                "-nostdin",
                "-nostats",
                "-v",
                "error",
                "-n",
                "-f",
                "rawvideo",
                "-s",
                "1024x384",
                "-pixel_format",
                "rgb24",
                "-r",
                "25",
                "-i",
                "-",
                "-i",
                str(wav),
                "-threads",
                "2",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "15",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-movflags",
                "+faststart",
                str(target),
            ]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
                for i in range(first, last):
                    frames = np.concatenate([raw(a, i), raw(b, i)], axis=2)
                    for j in indices[indices // TICKS == i] % TICKS:
                        proc.stdin.write(frames[j].tobytes())
                proc.stdin.close()
                if proc.wait(timeout=25):
                    raise RuntimeError("Failed encoding")
        streams = json.loads(
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(target)],
                timeout=15,
            )
        )["streams"]
        if (
            [k["codec_name"] for k in streams] != ["h264", "aac"]
            or int(streams[0]["nb_frames"]) != len(ticks)
            or any(
                float(k["start_time"]) != 0
                or abs(float(k["duration"]) - len(ticks) / 25) > 0.002
                for k in streams
            )
        ):
            raise ValueError("Encoded clip changed the frame or sound clock")
        yield dict(
            file=target.name,
            mark=t,
            begin=int(ticks[0]),
            end=int(ticks[-1]) + 1,
            unique=len(set(indices)),
            sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        )
