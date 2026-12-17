"""Offline reference only. Never compare this wall clock to hot block service.

This is the vendor script's generation interval with the first-frame input.
It loads a complete PCM file. It does not publish interrupted packets.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import wave
from pathlib import Path

from inputs import ASSETS, ROOT, digest

from phase3 import thermal
from phase3.waveform import FS, waveform

PIN = "f856335f983f44e70cce275a6cd11649e812fb2f084a0b926b5bc9a92b6dc006"
MODEL = "08dea67ed3d35a75da49b056ce2ca59a0e9ce538b429143fb9022c9bd5c3b145"


def compatible_entrypoint(script, out, anchor=None):
    """Keep the pinned checkout intact. Its entrypoint omits a required argument."""
    code = script.read_text("utf8")
    needle = "    pipeline = ARA2VidDistilledPipeline(\n"
    if code.count(needle) != 1 or "loras=" in code:
        raise ValueError("Unknown constructor. Recheck whether compatibility is needed")
    written = out / "inference_empty_loras.py"
    adapted = code.replace(needle, needle + "        loras=(),\n")
    if anchor is not None:
        adapted = adapted.replace(
            needle,
            "    from phase45.anchor import install\n"
            f"    install({anchor!r})\n" + needle,
        )
    written.write_text(adapted, encoding="utf8")
    return written


def main():
    p = argparse.ArgumentParser()
    p.add_argument("repo", type=Path, help="Checkout of the pinned upstream release")
    p.add_argument("--frames", type=int, default=2001, choices=(145, 2001))
    p.add_argument("--portrait", choices=("call02", "call07"), default="call07")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--cache", action="store_true")
    p.add_argument("--alignment", choices=("stock", "zero", "five", "seven"))
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    script = a.repo.resolve() / "inference.py"
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=script.parent, text=True
    ).strip()
    chk = ASSETS / "checkpoints"
    file = chk / "AvatarForever/avatarforever-ltx-2.3-22b.safetensors"
    repo = Path(__file__).resolve().parents[3]
    image = repo / "realtime/demo-avatars" / (a.portrait + ".png")
    if digest(script) != PIN or digest(file) != MODEL:
        raise RuntimeError("Changed release source or weights")
    parts = [
        script.parent / "packages" / key / "src"
        for key in ("ltx-core", "ltx-pipelines")
    ]
    if not all(d.is_dir() for d in parts):
        raise ValueError("Incomplete checkout")
    if revision != "de4deb6a55c9567a17dad58d67390fe089993630":
        raise ValueError("Unexpected upstream revision")
    if a.alignment and not (a.fast and a.cache and a.frames == 2001):
        raise ValueError("Use only for the four-step cached upstream study")
    compat = compatible_entrypoint(script, ROOT, a.alignment)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(script.parent)]
        + [str(d) for d in parts]
        + [env.get("CHERT_EXTRA_PACKAGES", "")]
    )
    if a.alignment:
        env["PYTHONPATH"] += os.pathsep + str(Path(__file__).resolve().parents[1])
    source, target = ROOT / "source.wav", ROOT / "result.mp4"
    record = waveform(64)[: a.frames * FS]
    with wave.open(str(source), "wb") as audio:
        audio.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        audio.writeframes(record.astype("<i2", copy=False).tobytes())
    cmd = [
        sys.executable,
        str(compat),
        "--distilled-checkpoint-path",
        str(file),
        "--gemma-root",
        str(chk / "gemma-3-12b-it-qat-q4_0-unquantized"),
        "--audio-path",
        str(source),
        "--first-frame-condition-image-path",
        str(image),
        "--num-frames",
        str(a.frames),
        "--output-path",
        str(target),
    ]
    if a.seed != 42:
        cmd.extend(["--seed", str(a.seed)])
    if a.fast:
        cmd.append("--fast-infer")
    if a.cache:
        cmd.append("--ar-history-feature-cache")
    meta = {
        "release": revision,
        "compatibility": "Explicit empty loras=() in the pipeline constructor",
        "script": digest(script),
        "entrypoint": digest(compat),
        "image": digest(image),
        "wave": digest(source),
        "frames": a.frames,
        "seed": a.seed,
        "alignment": a.alignment,
        "fast": a.fast,
        "cache": a.cache,
    }
    (ROOT / "protocol.json").write_text(json.dumps(meta))
    before = thermal.sample()
    begin = time.monotonic()
    generation = None
    with subprocess.Popen(
        cmd,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        encoding="utf8",
        errors="replace",
    ) as proc:
        for line in proc.stdout:
            match = re.search(
                r"Generation finished in ([\d.]+)s \((\d+) frames\)", line
            )
            if match:
                if int(match[2]) != a.frames:
                    raise ValueError("Wrong frame count")
                generation = float(match[1])
            print(line.rstrip(), flush=True)
        if proc.wait():
            raise RuntimeError("Upstream process failed")
    elapsed = time.monotonic() - begin
    if not generation or generation > elapsed + 0.01:
        raise ValueError("Cannot verify timing")
    (stream,) = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,r_frame_rate,nb_read_frames",
                "-of",
                "json",
                str(target),
            ]
        )
    )["streams"]
    if (
        stream["width"],
        stream["height"],
        stream["r_frame_rate"],
        int(stream["nb_read_frames"]),
    ) != (768, 512, "25/1", a.frames):
        raise ValueError("Geometry or decoded count mismatch")
    after = thermal.sample()
    if a.alignment:
        rest = json.loads((ROOT / "rests.json").read_text())
        if rest != {"rests": 63, "seconds": 0.45}:
            raise ValueError("Unknown cooling schedule")
        meta.update(endpoint_sha=digest(ROOT / "endpoints.json"), **rest)
    meta.update(
        script_seconds=elapsed,
        generation_seconds=generation,
        offline_fps=a.frames / generation,
        movie=digest(target),
        thermal={k: after[k] - before[k] for k in before},
    )
    if any(meta["thermal"].values()):
        (ROOT / "rejected.json").write_text(json.dumps(meta))
    thermal.verify(before, after)
    (ROOT / "complete.json").write_text(json.dumps(meta))
    print(meta)


if __name__ == "__main__":
    main()
