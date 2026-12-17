"""Check decoded output of the independent 2,001-tick reference.

This is an offline clock. All sound and portraits stay on the research host.
Score raw 25 Hz movies as written rather than applying the display mask.
"""

import argparse
import json
import subprocess
import wave
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .intervals import write

SIZE = 250
TICKS = 2001
FS = 1920


def waveform(path):
    with wave.open(str(path)) as fp:
        if (
            fp.getframerate(),
            fp.getnchannels(),
            fp.getsampwidth(),
            fp.getnframes(),
        ) != (48000, 1, 2, TICKS * FS):
            raise ValueError("Different source track")
        return np.frombuffer(fp.readframes(fp.getnframes()), "<i2")


def delay(ref, heard, radius=24000):
    """Positive lag means that decoded sound trails the source PCM."""
    from scipy.signal import correlate

    x = ref.astype(np.float32)
    y = heard.astype(np.float32)
    if (
        x.ndim != 1
        or y.ndim != 1
        or len(x) < 5 * radius
        or abs(len(y) - len(x)) > radius
    ):
        raise ValueError("Audio length mismatch")
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    x = x - x.mean()
    y = y - y.mean()
    a = x[radius : n - radius]
    norm = float(np.linalg.norm(a))
    if norm < 1.0 or np.linalg.norm(y) < 1.0:
        raise ValueError("No audible match")
    values = correlate(y, a, mode="valid", method="fft")
    j = int(np.argmax(values))
    other = np.linalg.norm(y[j : j + len(a)])
    if not np.isfinite(values[j]) or other < 1.0:
        raise ValueError("No supported audio overlap")
    return j - radius, float(values[j] / (norm * other))


def probe(movie, width, height, count=TICKS):
    opts = ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(movie)]
    metadata = json.loads(subprocess.check_output(opts, timeout=60))["streams"]
    (video,) = [s for s in metadata if s["codec_type"] == "video"]
    (sound,) = [s for s in metadata if s["codec_type"] == "audio"]
    if (
        (video["width"], video["height"], video["r_frame_rate"])
        != (width, height, "25/1")
        or abs(float(video["duration"]) - count / 25) > 0.04
        or abs(float(sound["duration"]) - count / 25) > 0.08
    ):
        raise ValueError("Unexpected geometry or track duration")
    stamps = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "frame=best_effort_timestamp_time",
                "-of",
                "json",
                str(movie),
            ],
            timeout=120,
        )
    )["frames"]
    first = float(video["start_time"])
    actual = np.array([float(d["best_effort_timestamp_time"]) for d in stamps])
    if len(actual) != count or not np.allclose(
        actual, first + np.arange(count) / 25, atol=0.0001, rtol=0
    ):
        raise ValueError("Irregular picture clock")
    return round(48000 * (float(sound["start_time"]) - first))


def decode_audio(movie, offset):
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "1",
            "-i",
            str(movie),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-f",
            "s16le",
            "pipe:1",
        ],
        timeout=90,
    )
    a = np.frombuffer(raw, "<i2")
    if abs(offset) > 48000:
        raise ValueError("Invalid origin")
    if offset < 0:
        return a[-offset:]
    return np.pad(a, (offset, 0))


def frames(movie, w, h, count=TICKS, size=SIZE):
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-xerror",
        "-threads",
        "2",
        "-i",
        str(movie),
        "-map",
        "0:v:0",
        "-vsync",
        "0",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
        try:
            for t in range(0, count, size):
                n = min(size, count - t)
                length = n * w * h * 3
                data = p.stdout.read(length)
                if len(data) != length:
                    raise ValueError("Truncated decode")
                yield t, np.frombuffer(data, np.uint8).reshape(n, h, w, 3)
            if p.stdout.read(1) or p.wait(timeout=40):
                raise ValueError("Unexpected stream tail")
        finally:
            p.stdout.close()
            if p.poll() is None:
                p.terminate()


def sections(folder):
    from inputs import digest

    doc = json.loads((folder / "complete.json").read_text())
    wavepath = folder / "source.wav"
    movie = folder / ("result.mp4" if "release" in doc else "loop.mp4")
    if (
        doc["frames"] != TICKS
        or digest(movie) != doc["movie"]
        or digest(wavepath) != doc["wave"]
    ):
        raise ValueError("Incomplete or changed input")
    w, h = map(int, doc.get("geometry", "768x512").split("x"))
    offset = probe(movie, w, h)
    heard = decode_audio(movie, offset)
    ref = waveform(wavepath)
    lag, corr = delay(ref, heard)
    return doc, frames(movie, w, h), heard, offset, lag, corr


def visuals(root, items):
    from .quality import native

    evaluate = native()
    rows = []
    for job in items:
        _doc, frame_iter, *_ = sections(root.parent / job)
        prior = anchor = None
        with closing(frame_iter):
            for t, x in frame_iter:
                if len(x) < SIZE:
                    continue
                light = x[:, 2::6, 2::6].astype(np.float32)
                observed = light.mean(axis=(1, 2, 3))
                if anchor is None:
                    anchor = np.median(observed)
                seq = light if prior is None else np.concatenate([prior, light])
                same = (np.diff(seq, axis=0) == 0).all(axis=(1, 2, 3)).sum()
                prior = light[-1:].copy()
                y = x[-t % 16 :: 16].copy()
                m = evaluate(None, y)
                if len(m) != len(y) or not np.isfinite(m).all():
                    raise ValueError("Unsupported image")
                rows.append(
                    {
                        "job": job,
                        "at": t,
                        "size": len(x),
                        "musiq": float(m.mean()),
                        "samples": len(y),
                        "dark": int(sum(observed < anchor / 2)),
                        "black": int(sum(observed < anchor * 0.1)),
                        "still": int(same),
                        "light": float(observed.mean()),
                    }
                )
                print(job, t, round(float(m.mean()), 3))
    return rows


def sync(root, items):
    import cv2
    import mediapipe as mp

    from phase3 import score_phonetic as syn

    cv2.setNumThreads(1)
    net = syn.setup()
    rows = []
    for job in items:
        _doc, frame_iter, waveform_data, offset, lag, corr = sections(root.parent / job)
        with (
            closing(frame_iter),
            TemporaryDirectory(dir=root) as d,
            mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True, max_num_faces=1
            ) as mesh,
        ):
            pcm = Path(d) / "clip.pcm"
            for t, x in frame_iter:
                if len(x) < SIZE:
                    continue
                pcm.write_bytes(
                    np.pad(
                        waveform_data[t * FS : (t + SIZE + 1) * FS], (0, FS * 2)
                    ).tobytes()
                )
                a, g = syn.speech(net, pcm, SIZE)
                try:
                    v = syn.vision(mesh, net, x)
                except ValueError as error:
                    if str(error) not in (
                        "Insufficient face coverage",
                        "Face too small",
                    ):
                        raise
                    v = None
                for shift in [-3, 0, 3]:
                    result = {
                        "windows": 0,
                        "distance": "",
                        "best": "",
                        "separation": "",
                        "lag_ms": "",
                    }
                    if v is not None:
                        try:
                            result = syn.score_curve(a, v, g, delay=shift)
                        except ValueError as error:
                            if str(error) != "Insufficient voiced support":
                                raise
                    rows.append(
                        dict(
                            job=job,
                            at=t,
                            container_ms=offset / 48,
                            delay_ms=lag / 48,
                            corr=corr,
                            visible=int(v is not None),
                            injected=shift * 40,
                            **result,
                        )
                    )
                print(job, t, rows[-2]["lag_ms"], lag, corr)
    return rows


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("metric", choices=["visuals", "sync"])
    p.add_argument("jobs", nargs="+")
    a = p.parse_args()
    if len(set(a.jobs)) != len(a.jobs):
        raise ValueError("Repeated movie")
    base = None
    for job in a.jobs:
        meta = json.loads((ROOT.parent / job / "complete.json").read_text())
        keys = tuple(meta[k] for k in ("image", "wave", "seed", "frames"))
        if base is not None and keys != base:
            raise ValueError("Different source")
        base = keys
    rows = (sync if a.metric == "sync" else visuals)(ROOT, a.jobs)
    write(ROOT / "sections.csv", rows)
    (ROOT / "complete.json").write_text(json.dumps(dict(rows=len(rows), **vars(a))))


if __name__ == "__main__":
    main()
