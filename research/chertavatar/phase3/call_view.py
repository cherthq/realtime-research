"""Make local side-by-side movies for the playback grid's matched phase.

Neither timing nor picture-quality metrics depend on this second encode.
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from phase2 import sound

from . import grid


def pts(path):
    meta = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_entries",
            "frame=pts_time",
            "-of",
            "json",
            str(path),
        ]
    )
    return np.array([float(r["pts_time"]) for r in json.loads(meta)["frames"]])


def measure(movie):
    # Measure changes on a common 320 x 240 grid before the comparison encode.
    values = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(movie),
            "-an",
            "-vf",
            "scale=320:240:flags=area",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    x = np.frombuffer(values, np.uint8).reshape(-1, 240, 320)
    return np.abs(np.diff(x.astype(np.int16), axis=0)).mean((1, 2)).round(4).tolist()


def assemble(root, dest, job, turn, ticks):
    paths = [root / name / (job + "-16-carry7.mp4") for name in ("gridlow", "gridhigh")]
    for p in paths:
        np.testing.assert_allclose(pts(p), np.arange(ticks) / 25, rtol=0, atol=2e-4)
    a, b = map(sound.soundtrack, paths)
    if not np.array_equal(a, b):
        raise ValueError("Can only share an audio track on identical replies")
    name = "call-" + job
    movie = dest / (name + ".mp4")
    first = dest / (name + ".jpg")
    filters = "[0:v]scale=640:480:flags=bicubic,setsar=1[l];[1:v]setsar=1[r];[l][r]hstack,select='not(eq(mod(n,25),24))'[v]"
    command = ["ffmpeg", "-nostdin", "-v", "error", "-n"]
    subprocess.run(
        [
            *command,
            "-i",
            str(paths[0]),
            "-i",
            str(paths[1]),
            "-filter_complex",
            filters,
            "-map",
            "[v]",
            "-map",
            "0:a:0",
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-preset",
            "fast",
            "-threads",
            "4",
            "-pix_fmt",
            "yuv420p",
            "-fps_mode",
            "passthrough",
            "-movflags",
            "+faststart",
            str(movie),
        ],
        check=True,
    )
    subprocess.run(
        [
            *command,
            "-i",
            str(movie),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            "-update",
            "1",
            str(first),
        ],
        check=True,
    )
    keep = [i for i in range(ticks) if i % 25 != 24]
    np.testing.assert_allclose(pts(movie), np.array(keep) / 25, rtol=0, atol=2e-4)
    if not np.array_equal(a, sound.soundtrack(movie)):
        raise ValueError("Soundtrack changed")
    return {
        "name": name,
        "methods": ["grid512", "grid640"],
        "ticks": ticks,
        "frames": len(keep),
        "offset": 0,
        "stress": False,
        "change": [measure(p) for p in paths],
        "marks": [round(v / 40) for v in (turn.marker, turn.marker + turn.delay)],
    }


def main(root):
    data = grid.resolution(root)
    movies = data["grid_movies"]
    turns = data["grid_turns"]
    dest = root / "callpair"
    dest.mkdir(exist_ok=False)
    records = []
    for key in ("answer", "math", "search"):
        match = turns[(turns.phase == 16) & (turns.case == key)]
        rows = movies[movies.name == key]
        if (
            len(match) != 2
            or len(rows) != 2
            or rows.frames.nunique() != 1
            or match.marker.nunique() != 1
            or np.ptp(match.delay.to_numpy()) > 0.01
        ):
            raise ValueError("Choose a shared timeline for the playback view")
        records.append(
            assemble(root, dest, key, match.iloc[0], int(rows.frames.iloc[0]))
        )
    (dest / "segments.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in records)
    )
    (dest / "complete.json").write_text(json.dumps({"pairs": len(records)}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("private", type=Path)
    main(p.parse_args().private)
