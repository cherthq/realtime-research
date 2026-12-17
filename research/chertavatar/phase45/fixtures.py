"""Optional, separate external-input study. Fetch data, never programs or oracles.

Credits: StreamEval contributors, StreamEval development inputs, CC BY 4.0.
See EXTERNAL.md for pinned URLs, adaptations and the limits of this diagnostic.
Run on a CPU with network access; all later renderer jobs run offline.
"""

import hashlib
import io
import json
import re
import time
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from math import gcd

import numpy as np

SOURCE = "https://raw.githubusercontent.com/StreamEval/StreamEval/e3babc20b83457dfc02914e2b64172401cdc833c/benchmark/v1/development/"
MEDIA = "https://huggingface.co/datasets/StreamEval/StreamEval/resolve/9cde56a10e3a5b081bff07b5d634564c8c974cd3/data/"
CASES = "c42b426f503bbe2aa8c7e006b333ff844e099a5c1d015fd1c489bb1cb061b60f"
MANIFEST = "443b80a135e5f82534f8443b23faa18a2f42173fd17fddacc46a489d9fb3f208"
IDS = tuple(f"{n:03d}" for n in range(61, 81))
RATE = 48000


def checked(url, expected, size=None):
    limit = 8 << 20
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=25) as response:
                if not response.url.startswith("https://"):
                    raise ValueError("Unexpected redirect")
                data = response.read(limit + 1)
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    if len(data) > limit or (size is not None and len(data) != size):
        raise ValueError("Unexpected media size")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Input checksum mismatch")
    return data


def choose(lines):
    picked = []
    for line in lines:
        item = json.loads(line)
        if item["scenario"] != "avatar_performance":
            continue
        code = item["base_id"]
        if item["case_id"] != f"sa.v1.{code}.avatar_performance":
            raise ValueError("Unexpected case")
        # Only use the portrait, speech and nominal times. No prompt text is
        # executed, forwarded to the model or used in the scores.
        sound = [
            (event["release"]["at_ms"], event["payload"]["asset_id"])
            for event in item["events"]
            if event["payload"]["type"] == "speech_audio"
        ]
        image = item["initialization"]["portrait_asset_id"]
        if sorted(item["asset_ids"]) != sorted([image, *(x[1] for x in sound)]):
            raise ValueError("Unmatched inputs")
        picked.append((code, item["duration_ms"], image, sound))
    if tuple(x[0] for x in picked) != IDS or sum(x[1] for x in picked) != 2100000:
        raise ValueError("Incomplete public panel")
    return picked


def upsample(data):
    from scipy.signal import resample_poly

    with wave.open(io.BytesIO(data)) as src:
        if src.getsampwidth() != 2 or src.getnchannels() != 1:
            raise ValueError("Expected mono, 16-bit speech")
        rate = src.getframerate()
        n = src.getnframes()
        samples = np.frombuffer(src.readframes(n), dtype="<i2")
    if rate < 8000 or rate > 96000 or len(samples) != n or not n:
        raise ValueError("Unsupported recording")
    g = gcd(rate, RATE)
    x = resample_poly(samples.astype(float), RATE // g, rate // g)
    return np.rint(x).clip(-32768, 32767).astype("<i2")


def place(duration, clips):
    pcm = np.zeros(duration * 48, dtype="<i2")
    spans = []
    for at, samples in clips:
        start = at * 48
        stop = start + len(samples)
        if start < (spans[-1][1] if spans else 0) or stop > len(pcm) or stop <= start:
            raise ValueError("Overlapping or clipped recording")
        pcm[start:stop] = samples
        spans.append([start, stop])
    return pcm, spans


def main():
    from inputs import ROOT
    from PIL import Image, ImageDraw

    picks = choose(checked(SOURCE + "cases.jsonl", CASES).splitlines())
    manifest = json.loads(checked(SOURCE + "manifest.json", MANIFEST))["assets"]

    def fetch(key, role):
        meta = manifest[key]
        if meta["role"] != role or not re.fullmatch(
            r"v1/(images/\d+\.(jpg|png)|audio/\d+\.wav)", meta["path"]
        ):
            raise ValueError("Unexpected asset role or path")
        return checked(MEDIA + meta["path"], meta["sha256"], meta["bytes"])

    def write(item):
        key, duration, image, clips = item
        pic = fetch(image, "performance_portrait")
        with Image.open(io.BytesIO(pic)) as raw:
            w, h = raw.size
            img = raw.convert("RGB")
        img.save(ROOT / f"{key}.png")
        x, spans = place(
            duration,
            [(ms, upsample(fetch(voice, "speech_audio"))) for ms, voice in clips],
        )
        np.save(ROOT / f"{key}.npy", x, allow_pickle=False)
        return dict(
            key=key,
            w=w,
            h=h,
            frames=len(x) // 1920,
            spans=spans,
            image=hashlib.sha256(img.tobytes()).hexdigest(),
            pcm=hashlib.sha256(x).hexdigest(),
        )

    board = Image.new("RGB", (5 * 177, 4 * 149), (30, 30, 30))
    draw = ImageDraw.Draw(board)
    index = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, row in enumerate(pool.map(write, picks)):
            x, y = 177 * (i % 5), 149 * (i // 5)
            with Image.open(ROOT / (row["key"] + ".png")) as image:
                image.thumbnail((176, 126))
                board.paste(image, (x + (176 - image.width) // 2, y))
            draw.text((x + 4, y + 126), row["key"])
            print(row["key"], row["w"], row["h"], len(row["spans"]))
            index.append(row)
    board.save(ROOT / "roster.jpg", quality=92)
    output = dict(cases=CASES, manifest=MANIFEST, series=index)
    (ROOT / "complete.json").write_text(json.dumps(output, indent=1) + "\n")


if __name__ == "__main__":
    main()
