"""Create silent private paired review clips from selected hashed renders."""

import argparse
import hashlib
import subprocess
from pathlib import Path

import cv2
import numpy as np


def comparison(folder, rows, offset, tick, name):
    items = []
    for title, digest in rows:
        arr = np.load(folder / (digest + ".npy"), mmap_mode="r", allow_pickle=False)
        assert hashlib.sha256(arr).hexdigest() == digest
        items.append((title, arr))
    write_comparison(folder.parent / "review", items, offset, tick, name)


def write_comparison(dest, items, offset, tick, name, width=512):
    assert len({len(a) for _, a in items}) == 1
    height = width * 3 // 4
    n = len(items[0][1])
    frames = [t for t in range(n) if (89 + offset + t) % 25 != 24]
    tile = []
    dest.mkdir(exist_ok=True)
    idx = int(np.argmin(np.abs(np.array(frames) - tick)))
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width * len(items)}x{height + 40}",
        "-framerate",
        "24",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest / (name + ".mp4")),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i, t in enumerate(frames):
            parts = []
            for title, arr in items:
                frame = arr[t]
                if frame.shape[:2] != (height, width):
                    interp = (
                        cv2.INTER_CUBIC if frame.shape[1] < width else cv2.INTER_AREA
                    )
                    frame = cv2.resize(frame, (width, height), interpolation=interp)
                canvas = cv2.copyMakeBorder(
                    frame, 40, 0, 0, 0, cv2.BORDER_CONSTANT, value=(22, 27, 35)
                )
                cv2.putText(
                    canvas,
                    f"{title}  /  {t - tick:+d} ticks",
                    (15, 27),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (245, 245, 245),
                    1,
                    cv2.LINE_AA,
                )
                parts.append(canvas)
            proc.stdin.write(np.hstack(parts).tobytes())
            if idx - 2 <= i <= idx + 2:
                tile.append(
                    np.vstack(
                        [
                            cv2.resize(
                                x,
                                (288, round(288 * (height + 40) / width)),
                                interpolation=cv2.INTER_AREA,
                            )
                            for x in parts
                        ]
                    )
                )
        proc.stdin.close()
        assert proc.wait() == 0
    assert cv2.imwrite(
        str(dest / (name + ".jpg")),
        cv2.cvtColor(np.hstack(tile), cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 94],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("offset", type=int)
    p.add_argument("tick", type=int)
    p.add_argument("name")
    p.add_argument("items", nargs="+", help="method=digest")
    args = p.parse_args()
    if not args.name.replace("-", "").isalnum():
        p.error("Invalid clip name")
    comparison(
        args.folder,
        [entry.split("=", 1) for entry in args.items],
        args.offset,
        args.tick,
        args.name,
    )
