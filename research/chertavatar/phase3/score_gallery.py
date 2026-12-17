"""Score the optional WAV comparison movies on their actual display clock.

The 25 Hz clock expected by SyncNet gets the last displayed picture at each
tick. Dropped ticks remain holds. The audio is independently decoded from the
same MP4. No landmark data, cutouts or embeddings leave this process.
"""

import argparse
import hashlib
import json
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .review import gallery_data


def visible(ticks, points):
    """Map 25 Hz samples to the most recent presentation, never the next one."""
    points = np.asarray(points)
    if (
        points.ndim != 1
        or not len(points)
        or points[0] != 0
        or np.any(np.diff(points) <= 0)
        or points[-1] >= ticks
        or points.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid picture timeline")
    return np.searchsorted(points, np.arange(ticks), side="right") - 1


def encoded(movie, spec):
    width = spec["shift"]
    meta = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-loglevel",
                "error",
                "-show_entries",
                "stream=codec_name,width,height,sample_rate,start_time:frame=pts_time,media_type",
                "-show_frames",
                "-of",
                "json",
                str(movie),
            ]
        )
    )
    v, a = meta["streams"]
    if (
        (v["codec_name"], v["width"], v["height"])
        != ("h264", 2 * width, 3 * width // 4)
        or a["codec_name"] != "aac"
        or int(a["sample_rate"]) != 48000
        or float(a["start_time"]) != 0
    ):
        raise ValueError("Unexpected coded tracks")
    pts = [float(f["pts_time"]) for f in meta["frames"] if f["media_type"] == "video"]
    np.testing.assert_allclose(
        pts, np.asarray(spec["points"]) / 25, atol=0.0002, rtol=0
    )
    return ["ffmpeg", "-nostdin", "-v", "error", "-threads", "3", "-i", str(movie)]


def score(root, task):
    from inputs import ROOT

    clips = gallery_data(root)
    count = 0
    checksum = None
    with ExitStack() as stack:
        if task == "sync":
            import cv2
            import mediapipe as mp

            from . import score_phonetic as sync

            cv2.setNumThreads(1)
            net = sync.setup()
            faces = stack.enter_context(
                mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1)
            )
            pcm = (
                Path(stack.enter_context(tempfile.TemporaryDirectory(dir=ROOT)))
                / "check.s16"
            )
        else:
            from . import score_iqa as tech

            net = tech.evaluator()
        records = stack.enter_context((ROOT / "decoded.jsonl").open("x"))
        for clip in clips:
            width = clip["shift"]
            path = (
                root
                / ("cycle" if width == 512 else "cyclewide")
                / (clip["id"] + ".mp4")
            )
            opts = encoded(path, clip)
            n = len(clip["curves"][0])
            if task == "sync":
                raw = subprocess.check_output(
                    [*opts, "-vn", "-ac", "1", "-f", "s16le", "-"]
                )
                current = hashlib.sha256(raw).hexdigest()
                if abs(len(raw) // 2 - n * 1920) > 1024 or (
                    checksum and current != checksum
                ):
                    raise ValueError("Coded audio changed between portraits")
                checksum = current
                pcm.write_bytes(raw)
                audio, active = sync.speech(net, pcm, n - 1)
            frames = np.frombuffer(
                subprocess.check_output(
                    [
                        *opts,
                        "-an",
                        "-fps_mode",
                        "passthrough",
                        "-pix_fmt",
                        "rgb24",
                        "-f",
                        "rawvideo",
                        "-",
                    ]
                ),
                np.uint8,
            ).reshape(len(clip["points"]), width * 3 // 4, 2 * width, 3)
            timeline = visible(n, clip["points"])
            for i, method in enumerate(("checkpoint", "joint")):
                pixels = frames[:, :, i * width : (i + 1) * width]
                label = {"key": clip["id"], "grid": width, "method": method}
                if task == "sync":
                    lip = sync.vision(faces, net, pixels[timeline[:-1]])
                    values = [
                        {
                            "shift_ms": 40 * j,
                            **sync.score_curve(audio, lip, active, delay=j),
                        }
                        for j in (-3, 0, 3)
                    ]
                else:
                    index = timeline[
                        np.rint(np.linspace(16, n - 17, num=8)).astype(int)
                    ]
                    values = list(tech.quality(pixels[index], net))
                for row in values:
                    print(json.dumps({**label, **row}, allow_nan=False), file=records)
                    count += 1
            del pixels, frames
            print(width, clip["id"], count, flush=True)
    (ROOT / "complete.json").write_text(
        json.dumps({"task": task, "movies": len(clips), "rows": count})
    )


if __name__ == "__main__":
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["sync", "detail"])
    score(ROOT.parent, p.parse_args().task)
