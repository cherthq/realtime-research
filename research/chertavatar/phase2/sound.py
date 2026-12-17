"""Check decoded movie sound. This never opens a provider or a microphone."""

import json
import subprocess

import numpy as np

RATE = 24000
STEP = 960  # one 40 ms model tick
LIMIT = 32768 * 10 ** (-46 / 20)


def ffmpeg(*args):
    # FFmpeg's interactive keyboard poll can stop a tmux job with SIGTTIN.
    return subprocess.check_output(args, stdin=subprocess.DEVNULL, timeout=90)


def soundtrack(movie):
    return np.frombuffer(
        ffmpeg(
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(movie),
            "-map",
            "0:a:0",
            "-f",
            "s16le",
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-",
        ),
        "<i2",
    )


def compare(original, other):
    """Keep a dropout even when only the other side of the pair is audible."""
    length = max(len(original), len(other))
    length += -length % STEP
    a, b = [
        np.pad(signal.astype(float), (0, length - len(signal))).reshape(-1, STEP)
        for signal in (original, other)
    ]
    u, v = (np.linalg.norm(t, axis=1) for t in (a, b))
    active = np.maximum(u, v) > np.sqrt(STEP) * LIMIT
    if not active.any():
        raise ValueError("No audible movie samples")
    scores = (a[active] * b[active]).sum(axis=1) / (u[active] * v[active]).clip(1)
    worst = int(np.flatnonzero(active)[scores.argmin()])
    return {
        "active": int(active.sum()),
        "silent_mismatch": int((np.minimum(u, v)[active] == 0).sum()),
        "below_095": int((scores < 0.95).sum()),
        "worst": float(scores.min()),
        "worst_ms": worst * 40,
    }


def tail(signal, cut):
    if not 0 < cut < len(signal) - RATE // 10:
        raise ValueError("Movie ends before the mute can be checked")
    pcm = signal[cut:].astype(float)
    windows = np.pad(pcm, (0, -len(pcm) % 480)).reshape(-1, 480)
    return {
        "post_mute_peak": int(abs(pcm).max()),
        "post_mute_active": int((np.mean(windows**2, axis=1) > LIMIT**2).sum()),
        "after_100_peak": int(abs(pcm[RATE // 10 :]).max()),
    }


def check(root, movies, *, control="stream7"):
    """Use the existing movie selection. Align on scheduled onset, never on correlation."""
    for (job, name, phase), group in movies.groupby(["job", "name", "phase"]):
        folder = root / job
        records = [
            json.loads(line)
            for line in (folder / "playback.jsonl").read_text().splitlines()
        ]
        turns = {
            t["mode"]: t for t in records if t["name"] == name and t["phase"] == phase
        }
        if (
            len(turns) != len(group)
            or set(turns) != set(group.method)
            or control not in turns
        ):
            raise ValueError("Unpaired movie audio")

        clips = {}
        for mode, t in turns.items():
            start = round((t["marker_ms"] + t["delay_ms"]) * 24)
            clips[mode] = soundtrack(folder / f"{name}-{phase}-{mode}.mp4")[start:]

        for mode, t in turns.items():
            label = {"job": job, "name": name, "method": mode, "phase": phase}
            if t["cut_ms"] is None:
                if mode != control:
                    if t["input_sha"] != turns[control]["input_sha"]:
                        raise ValueError("Different input soundtracks")
                    yield {**label, **compare(clips[control], clips[mode])}
            else:
                cut = round(
                    (t["cut_ms"] + t["cut_error_ms"] + t["mute_dispatch_ms"]) * 24
                )
                yield {**label, **tail(clips[mode], cut)}
