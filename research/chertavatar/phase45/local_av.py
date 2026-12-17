"""Check compressed pictures against the audio from each local receiver.

Represent the actual playback clock including gaps. Renderers emit 25 source
ticks per second. Simulate the existing display mask by holding the previously
visible picture for the 25th tick. This does not measure any phone or network.
"""

import argparse
import hashlib
import json
import subprocess
from multiprocessing import get_context
from tempfile import TemporaryDirectory

import numpy as np

from .intervals import write


def clock(packets, pcm):
    frames = 0
    tick = 960
    end = 0
    times = []
    wave = []
    sound = 0
    for first, size, speech, at, *_ in packets:
        if size <= 0 or first != frames or at < end or at - end > 8 * 24000:
            raise ValueError("Discontinuous stream")
        visible = np.arange(frames, frames + size) % 25 != 24
        times.append(at + np.arange(size) * tick)
        wave.append(np.zeros(at - end, dtype=np.int16))
        # The receiver stores no PCM bytes for an idle packet. A nonempty
        # packet spans its full duration, including padding around speech.
        # Its speech count is in source (48 kHz) samples.
        if not 0 <= speech <= 2 * size * tick:
            raise ValueError("Invalid speech count")
        if speech:
            wave.append(pcm[sound : sound + size * tick])
            sound += size * tick
        else:
            wave.append(np.zeros(size * tick, dtype=np.int16))
        if not visible.any():
            raise ValueError("No displayable frame")
        frames += size
        end = at + size * tick
    if len(pcm) != sound or packets[0][3] != 0:
        raise ValueError("Receiver audio duration mismatch")
    # Use the actual packet boundaries even for sub-tick handoffs.
    source = (
        np.searchsorted(
            np.concatenate(times), np.arange(tick // 2, end, tick), side="right"
        )
        - 1
    )
    held = source - (source % 25 == 24).astype(int)
    result = np.concatenate(wave)
    if result.size != end or held.min() < 0 or held.max() >= frames:
        raise ValueError("Malformed receiver timeline")
    return held, result


def recover(folder, r):
    name = f"{r['name']}-{r['phase']}-{r['mode']}"
    sha = hashlib.sha256
    payload = (folder / (name + ".h264")).read_bytes()
    pos = 0
    for n, digest in zip(r["video_bytes"], r["video_digests"], strict=True):
        if n <= 0 or sha(payload[pos : pos + n]).hexdigest() != digest:
            raise ValueError("Changed video packet")
        pos += n
    if pos != len(payload) or len(r["video_bytes"]) != len(r["packets"]):
        raise ValueError("Video length mismatch")
    pcm = np.fromfile(folder / (name + ".pcm"), dtype="<i2")
    if len(pcm) != r["sink_len"] or sha(pcm.tobytes()).hexdigest() != r["sink_sha"]:
        raise ValueError("Changed waveform")
    timing, wave = clock(r["packets"], pcm)
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-xerror",
            "-f",
            "h264",
            "-i",
            "pipe:0",
            "-vsync",
            "0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        input=payload,
        capture_output=True,
        check=True,
        timeout=90,
    ).stdout
    y = np.frombuffer(raw, np.uint8).reshape(-1, 384, 512, 3)
    if len(y) != sum(packet[1] for packet in r["packets"]):
        raise ValueError("Decoder lost pictures")
    return y[timing], wave


def score(folder, r, net, mesh, scratch):
    from scipy.signal import resample_poly

    from phase3 import score_phonetic as syn

    images, wave = recover(folder, r)
    # The original checker consumes a 48 kHz input. Restore its clock using
    # the audio that actually reached this sink, not the original input.
    wav48 = resample_poly(wave.astype(float), 2, 1)
    with TemporaryDirectory(dir=scratch) as d:
        from pathlib import Path

        path = Path(d) / "local.pcm"
        pcm = np.rint(wav48).clip(-32768, 32767).astype("<i2")
        np.pad(pcm, (0, 2 * 1920)).tofile(path)
        a, g = syn.speech(net, path, len(images))
    y = syn.vision(mesh, net, images)
    rows = []
    for off in [-3, 0, 3]:
        m = syn.score_curve(a, y, g, delay=off)
        rows.append(
            {
                "name": r["name"],
                "phase": r["phase"],
                "mode": r["mode"],
                "injected": off * 40,
                "length": len(images),
                **m,
            }
        )
    return rows


def group(args):
    import cv2
    import mediapipe as mp
    from inputs import ROOT

    from phase3 import score_phonetic as syn

    cv2.setNumThreads(1)
    net = syn.setup()
    folder, items = args
    rows = []
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1
    ) as mesh:
        for r in items:
            rows.extend(score(folder, r, net, mesh, ROOT))
            print(r["name"], r["phase"], r["mode"], rows[-2]["lag_ms"])
    return rows


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    folder = ROOT.parent / a.run
    turns = list(map(json.loads, (folder / "playback.jsonl").read_text().splitlines()))
    if len(turns) != json.loads((folder / "complete.json").read_text())["turns"] or any(
        r["cut_ms"] is not None or r["name"] == "pulse" for r in turns
    ):
        raise ValueError("Whole utterances only")
    if not 1 <= a.jobs <= min(6, len(turns)):
        raise ValueError("Invalid parallelism")
    with get_context("spawn").Pool(a.jobs) as pool:
        output = pool.map(group, [(folder, turns[i :: a.jobs]) for i in range(a.jobs)])
    flat = sorted(
        [r for s in output for r in s],
        key=lambda r: (r["name"], r["phase"], r["mode"], r["injected"]),
    )
    write(ROOT / "alignment.csv", flat)
    (ROOT / "complete.json").write_text(
        json.dumps({"source": a.run, "rows": len(flat)})
    )


if __name__ == "__main__":
    main()
