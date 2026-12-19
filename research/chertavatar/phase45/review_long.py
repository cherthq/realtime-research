"""Build private, time-locked A/B views from verified archived samples only."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .horizon import audio, count
from .sequence import FS


def windows(mixed):
    # Late bounds are multiples of the 25-block sound cycle, within the
    # retained full-rate spans. Keep media within the requested duration.
    return (0, 700, 100) if mixed else (2, 1402, 64)


def playback_indices(first, n):
    ticks = np.arange(first * 32, first * 32 + n)
    if (ticks[0] + 89) % 25 == 24:
        raise ValueError("Excerpt needs a previous picture")
    return np.arange(n) - ((ticks + 89) % 25 == 24).astype(int)


def sha(x):
    return sha256(x.tobytes()).hexdigest()


def group(paths, pcm, expected, mixed, who):
    rendered, anchors = [], set()
    for dest, arm in zip(paths, expected, strict=True):
        cfg = json.loads((dest / "protocol.json").read_text())
        meta = json.loads((dest / "complete.json").read_text())
        data = [json.loads(x) for x in (dest / "blocks.jsonl").read_text().splitlines()]
        rows = (cfg["mode"], cfg["steps"], cfg["guard"])
        if (
            rows != arm
            or cfg["portrait"] != who
            or cfg["pcm"] != sha(pcm)
            or cfg.get("mixture", False) != mixed
            or cfg["style"]
            or not meta["recorded"]
            or len(data) != meta["samples"]
            or len(data) != count(900 if mixed else 1800)
        ):
            raise ValueError("Unexpected clip input")
        anchors.add((cfg["seed"], meta["recorded"]))
        a, b, n = windows(mixed)
        if not np.array_equal(
            pcm[a * 32 * FS : (a * 32 + n) * FS], pcm[b * 32 * FS : (b * 32 + n) * FS]
        ):
            raise ValueError("Unmatched audio")
        regions = []
        for k in (a, b):
            chunks = []
            for i in range(k, k + (n + 31) // 32):
                frames = np.load(dest / f"sample-{i}.npy", allow_pickle=False)
                rec = data[i]
                if (
                    rec["i"] != i
                    or frames.shape != (32, 384, 512, 3)
                    or frames.dtype != np.uint8
                    or rec["sha"] != rec["sampled"]
                    or rec["sha"] != sha(frames)
                    or rec["clock"] != (89 + 32 * (i + 1)) * FS
                ):
                    raise ValueError("Incomplete archived frames")
                chunks.append(frames)
            regions.append(np.concatenate(chunks)[playback_indices(k, n)])
        rendered.append(np.concatenate(regions, axis=1))
    if len(anchors) != 1:
        raise ValueError("Different noise or initialization")
    return np.concatenate(rendered, axis=2)


def encode(file, rgb, sound):
    n, h, w, _ = rgb.shape
    if len(sound) != n * FS or sound.dtype != np.int16:
        raise ValueError("Mismatched movie clock")
    with tempfile.TemporaryDirectory(dir=file.parent) as folder:
        pcm = Path(folder) / "heard.pcm"
        pcm.write_bytes(sound.tobytes())
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-n",
                "-nostdin",
                "-f",
                "rawvideo",
                "-s",
                f"{w}x{h}",
                "-pix_fmt",
                "rgb24",
                "-r",
                "25",
                "-i",
                "pipe:0",
                "-f",
                "s16le",
                "-ar",
                "48000",
                "-ac",
                "1",
                "-i",
                str(pcm),
                "-c:v",
                "libx264",
                "-threads",
                "3",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "15",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-movflags",
                "+faststart",
                str(file),
            ],
            input=memoryview(rgb).cast("B"),
            check=True,
        )
    check = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-show_streams",
                "-of",
                "json",
                str(file),
            ]
        )
    )["streams"]
    video, speech = check
    if (
        int(video["nb_read_frames"]) != n
        or video["width"] != w
        or video["height"] != h
        or speech["codec_type"] != "audio"
        or video["avg_frame_rate"] != "25/1"
        or any(
            float(t["start_time"]) != 0 or abs(float(t["duration"]) - n / 25) > 0.001
            for t in check
        )
    ):
        raise ValueError("Invalid encoded clip")
    return {
        "ticks": n,
        "rgb": sha(rgb),
        "pcm": sha(sound),
        "media": sha256(file.read_bytes()).hexdigest(),
    }


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument(
        "--people",
        nargs="+",
        choices=("01", "03", "04", "05", "06", "08", "09", "10"),
        required=True,
    )
    p.add_argument("--reference", type=Path)
    p.add_argument("--mixed", action="store_true")
    a = p.parse_args()
    source = ROOT.parent
    pcm = audio(count(900 if a.mixed else 1800), a.mixed)
    start, _, length = windows(a.mixed)
    output = {}
    for who in a.people:
        if a.mixed:
            jobs = [source / ("mix" + k + who) for k in "cx"]
            arms = [("fast", 4, k) for k in ("plain", "weak")]
        else:
            jobs = [
                source / ("longw" + who),
                (a.reference or source) / ("longc" + who),
                source / ("longd" + who),
            ]
            arms = [("whole", 4, "plain"), ("fast", 4, "plain"), ("fast", 2, "plain")]
        frames = group(jobs, pcm, arms, a.mixed, "call" + who)
        output[who] = encode(
            ROOT / (who + ".mp4"),
            frames,
            pcm[start * 32 * FS : (start * 32 + length) * FS],
        )
        print(who, length, "verified")
        del frames
    (ROOT / "complete.json").write_text(json.dumps(output, sort_keys=True))


if __name__ == "__main__":
    main()
