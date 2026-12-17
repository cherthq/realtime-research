"""Review the input-sized picture at a common 768 grid and regular display clock."""

import argparse
import json

import cv2
import numpy as np
import score
from inputs import ASSETS, ROOT, cases

from phase3.score_review import write


def clips(job, method, *, all_cases=False):
    path = ROOT.parent / job
    done = json.loads((path / "complete.json").read_text())
    frames = score.rows(path / "clips.jsonl")
    if done["thermal_us"] != {"HW": 0, "SW": 0} or len(frames) != done["clips"]:
        raise ValueError("Invalid render series")
    return {
        (r["key"], r["shift"]): r
        for r in frames
        if r["method"] == method and (all_cases or r["key"].startswith("case-1-"))
    }


def scaled(job, row, w):
    h = row["digest"]
    x = np.load(ROOT.parent / job / (h + ".npy"), allow_pickle=False)
    if score.sha(x) != h or x.shape[1:] != (w * 3 // 4, w, 3) or x.dtype != np.uint8:
        raise ValueError("Wrong view")
    if w == 768:
        return x
    return np.stack(
        [cv2.resize(f, (768, 576), interpolation=cv2.INTER_CUBIC) for f in x]
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--confirm", action="store_true")
    confirm = cli.parse_args().confirm
    sources = {i["key"]: i["source"] for i in cases()}
    high = "confirm768" if confirm else "layout768"
    primary = clips(high, "layout", all_cases=confirm)
    labels = ("confirm512", "confirm640") if confirm else ("wide6", "tile768")
    sizes = (512, 640) if confirm else (640, 768)
    methods = ("layout", "layout") if confirm else ("balance", "tile")
    others = tuple(
        clips(j, m, all_cases=confirm) for j, m in zip(labels, methods, strict=True)
    )
    if len(primary) != (32 if confirm else 8) or any(
        primary.keys() != x.keys() for x in others
    ):
        raise ValueError("Unpaired speakers")
    for key, shift in sorted(primary):
        r = primary[key, shift]
        x = scaled(high, r, 768)
        for job, size, records in zip(labels, sizes, others, strict=True):
            s = records[key, shift]
            if any(
                s[k] != r[k]
                for k in ("offset", "seed", "key", "shift", "pause", "stress")
            ):
                raise ValueError("Timing or seed mismatch")
            if size == 768 and s["noise_sha"] != r["noise_sha"]:
                raise ValueError("Different denoising input")
            y = scaled(job, s, size)
            pair = (y, x) if size < 768 else (x, y)
            data = np.concatenate(pair, axis=2)
            name = f"{job}-{key}-{shift}"
            n = write(
                ROOT / (name + ".mp4"),
                data,
                r,
                ASSETS / "continuous" / sources[key] / "recorded.pcm",
                cover=False,
            )

            def changes(ary):
                light = np.stack([cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in ary])
                return (
                    np.abs(np.diff(light.astype(np.int16), axis=0))
                    .mean((1, 2))
                    .round(4)
                    .tolist()
                )

            score.append(
                "segments.jsonl",
                {
                    "name": name,
                    "job": job,
                    "key": key,
                    "shift": shift,
                    "ticks": len(x),
                    "frames": n,
                    "offset": r["offset"],
                    "pause": r["pause"],
                    "series": [changes(v) for v in pair],
                },
            )
            print(name, n, flush=True)
    (ROOT / "complete.json").write_text(json.dumps({"pairs": len(primary) * 2}))


if __name__ == "__main__":
    main()
