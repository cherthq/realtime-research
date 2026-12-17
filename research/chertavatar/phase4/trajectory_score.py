"""Validate complete trajectories. Measure sampled technical detail after coding."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from .trajectory import STUDIES, roster


def visible(center):
    return center + int((89 + center) % 25 == 24)


def select(gop):
    return [visible(gop * 32 + u) - gop * 32 for u in (13, 47)]


def review(job, root):
    import score

    from phase3.score_review import write
    from phase3.waveform import FS, waveform

    from .color_watch import read
    from .face_score import load_pair

    folder = root.parent / job
    who, n, seed = roster(job)
    modes = STUDIES[job]
    x = waveform(n)
    cfg = json.loads((folder / "protocol.json").read_text())
    counter = json.loads((folder / "complete.json").read_text())
    idx = read(folder / "blocks.jsonl", ("portrait", "method", "i"))
    if (
        cfg["seed"] != seed
        or score.sha(x) != cfg["pcm"]
        or tuple(cfg["arms"]) != modes
        or counter["n"] != len(idx)
        or len(idx) != len(modes) * n * len(who)
    ):
        raise ValueError("Changed rollout fixture")
    for name in who:
        frames = {m: [] for m in modes}
        video = []
        first = 6
        for i in range(0, n, 2):
            rendered, counts = load_pair(folder, name, idx, i, modes)
            for m in modes:
                frames[m].extend(rendered["coded", m][select(i)])
                score.append(
                    "gops.jsonl", {"key": name, "method": m, "i": i, "bytes": counts[m]}
                )
            if first <= i < first + 10:
                video.append(
                    np.concatenate([rendered["coded", m] for m in modes], axis=2)
                )
        for m in modes:
            y = np.stack(frames[m])
            np.save(root / f"{name}-{m}.npy", y, allow_pickle=False)
            score.append(
                "samples.jsonl",
                {"key": name, "method": m, "n": len(y), "sha": score.sha(y)},
            )
        with tempfile.TemporaryDirectory(dir=root) as td:
            pcm = Path(td) / "input.pcm"
            x[first * 32 * FS : (first + 10) * 32 * FS].tofile(pcm)
            shown = write(
                root / (name + "-coded.mp4"),
                np.concatenate(video),
                {"offset": first * 32},
                pcm,
                cover=False,
            )
        score.append("movies.jsonl", {"key": name, "start": first * 32, "shown": shown})
        print(name, shown, flush=True)
    (root / "complete.json").write_text(
        json.dumps(
            {"clips": len(who), "samples": len(who) * len(modes), "gops": len(idx) // 2}
        )
    )


def score_images(job, root):
    import hashlib

    import torch

    from phase3.score_iqa import evaluator, quality

    torch.set_num_threads(3)
    folder = root.parent / (job + "-view")
    data = [json.loads(s) for s in (folder / "samples.jsonl").read_text().splitlines()]
    if len(data) != json.loads((folder / "complete.json").read_text())["samples"]:
        raise ValueError("Missing samples")
    model = evaluator()
    count = 0
    with (root / "technical.jsonl").open("x") as stream:
        for item in data:
            key, method = item["key"], item["method"]
            values = np.load(folder / f"{key}-{method}.npy", allow_pickle=False)
            if (
                values.shape != (24, 384, 512, 3)
                or hashlib.sha256(values.tobytes()).hexdigest() != item["sha"]
            ):
                raise ValueError("Unmatched scoring input")
            for i in range(0, 24, 8):
                for line in quality(values[i : i + 8], model):
                    print(
                        json.dumps(
                            dict(key=key, method=method, i=i, **line), allow_nan=False
                        ),
                        file=stream,
                    )
                    count += 1
            print(key, method, count, flush=True)
    (root / "complete.json").write_text(json.dumps({"rows": count}))


def main():
    from inputs import ROOT

    cli = argparse.ArgumentParser()
    cli.add_argument("operation", choices=("score", "review"))
    cli.add_argument("study", choices=STUDIES)
    args = cli.parse_args()
    (review if args.operation == "review" else score_images)(args.study, ROOT)


if __name__ == "__main__":
    main()
