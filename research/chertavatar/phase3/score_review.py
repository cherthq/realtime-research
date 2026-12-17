"""Private synchronized review reels from the original, digest-checked renders.

One video track contains a left/right pair. Preserve the native 40 ms PTS
and drop the same ticks as the application. PCM begins at the original
recording offset, without a timing adjustment between conditions.
"""

import argparse
import json
import re
import subprocess

import numpy as np
from inputs import ASSETS, ROOT, cases


def pair(folder, rows, methods):
    import score

    a, b = [rows[m] for m in methods]
    if any(
        a[k] != b[k] for k in ("offset", "seed", "key", "noise_sha", "shift", "pause")
    ):
        raise ValueError("Incompatible pair")
    pictures = []
    for r in [a, b]:
        video = np.load(
            folder / (r["digest"] + ".npy"), mmap_mode="r", allow_pickle=False
        )
        size = (
            (480, 640)
            if r["method"] in ("cubic5", "mixed5", "tempo5", "strength5")
            else (384, 512)
        )
        if video.shape[1:] != (*size, 3) or score.sha(video) != r["digest"]:
            raise ValueError("Incomplete frames")
        pictures.append(video)
    return np.concatenate(pictures, axis=2)


def write(movie, rgb, meta, pcm, *, cover=True):
    start = 89 + meta["offset"]
    mask = f"select='not(eq(mod(n+{start},25),24))'"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{rgb.shape[2]}x{rgb.shape[1]}",
        "-framerate",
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
        "-vf",
        mask,
        "-fps_mode",
        "passthrough",
        "-t",
        str(len(rgb) / 25),
        "-c:v",
        "libx264",
        "-crf",
        "13",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "4",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(movie),
    ]
    subprocess.run(cmd, input=rgb.tobytes(), check=True)
    frames = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v",
            "-show_entries",
            "frame=pts_time",
            "-of",
            "json",
            str(movie),
        ]
    )
    pts = np.asarray([float(f["pts_time"]) for f in json.loads(frames)["frames"]])
    ticks = np.arange(len(rgb))
    keep = ticks[(ticks + start) % 25 != 24]
    np.testing.assert_allclose(pts, keep / 25, atol=0.0002, rtol=0)
    if not cover:
        return len(keep)
    import cv2

    if not cv2.imwrite(
        str(movie.with_suffix(".jpg")), cv2.cvtColor(rgb[keep[0]], cv2.COLOR_RGB2BGR)
    ):
        raise OSError("Cannot write cover")
    return len(keep)


def main():
    import cv2
    import score

    parser = argparse.ArgumentParser()
    parser.add_argument("job")
    parser.add_argument("--methods", nargs=2, default=["checkpoint", "match"])
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    folder = ROOT.parent / args.job
    raw = score.rows(folder / "clips.jsonl")
    if len(raw) != json.loads((folder / "complete.json").read_text())["clips"]:
        raise ValueError("Missing renders")
    sources = {r["key"]: r["source"] for r in cases()}
    grouped = {}
    for r in raw:
        if r["stress"] and not args.stress:
            continue
        key = r["key"]
        if key not in sources or not re.fullmatch("[a-z0-9-]+", key):
            raise ValueError("Unknown recording")
        name = f"{key}-{r['shift']}"
        rec = grouped.setdefault(name, {})
        if r["method"] in rec:
            raise ValueError("Duplicate method")
        rec[r["method"]] = r
    for name, entry in sorted(grouped.items()):
        x = pair(folder, entry, args.methods)
        r = entry[args.methods[0]]
        pcm = ASSETS / "continuous" / sources[r["key"]] / "recorded.pcm"
        ticks = write(ROOT / (name + ".mp4"), x, r, pcm)
        luma = np.stack([cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in x])
        change = np.abs(np.diff(luma.astype(np.int16), axis=0))
        score.append(
            "segments.jsonl",
            {
                "name": name,
                "change": [
                    z.mean((1, 2)).round(4).tolist()
                    for z in np.split(change, 2, axis=2)
                ],
                "methods": args.methods,
                "frames": ticks,
                "ticks": len(x),
                "offset": r["offset"],
                "pause": r["pause"],
                "stress": r["stress"],
            },
        )
        print(name, ticks, flush=True)
    (ROOT / "complete.json").write_text(json.dumps({"pairs": len(grouped)}))


if __name__ == "__main__":
    main()
