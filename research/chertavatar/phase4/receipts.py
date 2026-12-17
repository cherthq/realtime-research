"""Extract only the availability time of each 40 ms tick in three saved replies.

The conversion bank is private. Check bytes against the *actual* appended
stream for every phase and only then emit timing and length data.
"""

import hashlib
import json
import os

import numpy as np


def schedule(chunks, pairs):
    stamps = np.array([ms * 1000 for ms, _ in chunks])
    ends = np.cumsum([len(buf) for _, buf in chunks])
    if not len(stamps) or np.any(np.diff(stamps) < 0):
        raise ValueError("Provider clock went backwards")
    active = False
    quiet = count = cursor = 0
    frames = []
    timeline = []
    for i, (block, x) in enumerate(pairs):
        cursor += len(block)
        if cursor > ends[-1] or len(block) != 960:
            raise ValueError("Unexpected original PCM rate")
        time = float(stamps[np.searchsorted(ends, cursor)])
        # Same 20 ms threshold, two preceding packets and trailing
        # 400 ms as in LiveAgent's ordinary, non-continuous replay.
        loud = np.mean(np.frombuffer(block, "<i2").astype(float) ** 2) > 48**2
        if not active and not loud:
            continue
        if not active:
            active = True
            for _, p in pairs[max(0, i - 2) : i]:
                frames.append(p)
                count += len(p)
        frames.append(x)
        count += len(x)
        quiet = 0 if loud else quiet + 1
        if quiet == 20:
            active = False
            quiet = 0
            pad = (-count) % 1920
            frames.append(np.zeros(pad, dtype=np.int16))
            count += pad
        while len(timeline) < count // 1920:
            timeline.append(time)
    if active or not timeline or 1920 * len(timeline) != count:
        raise ValueError("Clipped response")
    return np.concatenate(frames), timeline


def main():
    import argparse

    from inputs import ROOT

    from phase2 import matched, traces

    argparse.ArgumentParser(description=__doc__).parse_args()
    bank = {
        k: traces.load(os.environ["CHERT_RUNS"], k)
        for k in ("math", "answer", "search")
    }
    frozen = matched.restore(ROOT.parent / "gridlow", bank)
    data = [
        json.loads(x)
        for x in (ROOT.parent / "pack/playback.jsonl").read_text().splitlines()
    ]
    n = 0
    with (ROOT / "ticks.jsonl").open("x") as stream:
        for k, source in bank.items():
            pcm, times = schedule(source.chunks, frozen[k])
            digest = hashlib.sha256(pcm.tobytes()).hexdigest()
            matches = [r for r in data if r["name"] == k and r["mode"] == "joint7"]
            if len(matches) != 8 or not all(
                r["exact"]
                and r["input_sha"] == digest
                and r["available_samples"] == len(pcm)
                and abs(times[0] - r["stages"]["voice"]) < 20
                for r in matches
            ):
                raise ValueError("Reconstruction failed against the private benchmark")
            for i, stamp in enumerate(times):
                print(
                    json.dumps(
                        {
                            "case": k,
                            "tick": i + 1,
                            "ms": stamp,
                            "matches": len(matches),
                        },
                        allow_nan=False,
                    ),
                    file=stream,
                )
            n += len(times)
    (ROOT / "complete.json").write_text(json.dumps({"rows": n}))


if __name__ == "__main__":
    main()
