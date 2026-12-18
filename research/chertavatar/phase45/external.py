"""Independent offline rendering on the optional StreamEval development assets."""

import argparse
import hashlib
import json
import time

import numpy as np

from .comparison import visible
from .fixtures import CASES, IDS, MANIFEST
from .sequence import FS

SHIFTS = {"lagone": 1, "lagtwo": 2}
METHODS = {
    **{name: (4, "fast") for name in SHIFTS},
    "whole": (4, "whole"),
    "split": (4, "fast"),
    "few": (2, "fast"),
    "guard": (4, "fast"),
    "guardlag": (4, "fast"),
    "layout": (4, "fast"),
    "offset": (4, "fast"),
    "fixed": (4, "whole"),
    "waist": (4, "whole"),
}


def panel(source):
    data = json.loads((source / "complete.json").read_text())
    if data["cases"] != CASES or data["manifest"] != MANIFEST:
        raise ValueError("Wrong public source")
    rows = data["series"]
    if [r["key"] for r in rows] != list(IDS) or sum(r["frames"] for r in rows) != 52500:
        raise ValueError("Missing development cases")
    return rows


def pad(x):
    if x.ndim != 1 or x.dtype != np.int16 or not x.size or x.size % FS:
        raise ValueError("Incorrect sample clock")
    return np.pad(x, (0, (-len(x)) % (32 * FS) + 7 * FS))


def ticks(item):
    """Raw 25 Hz video. Native positions, with the 24 Hz presentation mask applied."""
    from .quality import ticks as quality_ticks

    frames = item["frames"]
    selected = np.arange(frames) % 4 == 0
    for start, stop in item["spans"]:
        selected[max(0, start // FS - 20) : min(frames, (stop + FS - 1) // FS + 20)] = (
            True
        )
    quality = [i * 32 + t for i in range(frames // 32) for t in quality_ticks(i, False)]
    keep = visible(frames)
    face = keep[selected[keep]]
    return np.union1d(face, quality), face, np.asarray(quality)


def pcm(src, item):
    x = np.load(src / (item["key"] + ".npy"), allow_pickle=False)
    if len(x) != FS * item["frames"] or hashlib.sha256(x).hexdigest() != item["pcm"]:
        raise ValueError("Recording mismatch")
    return x


def opening(b, item, src):
    import fixed as f
    from PIL import Image

    key = item["key"]
    image = src / (key + ".png")
    with Image.open(image) as img:
        if hashlib.sha256(img.convert("RGB").tobytes()).hexdigest() != item["image"]:
            raise ValueError("Image mismatch")
    data = pad(pcm(src, item))
    keep, _, _ = ticks(item)
    n = (item["frames"] + 31) // 32
    seed = 917228 + int(key)
    b.seed = seed
    b.open_session(image)
    silent = np.zeros((f.START + 7) * FS, np.int16)
    for _ in range(3):
        f.gen(b, f.audio(b, silent))
    state = f.take(b)
    if state[0] != f.START * FS:
        raise ValueError("Incorrect prefix")
    return key, seed, data, keep, n, state


def render(b, g, item, src, method, mode, cool):
    import fixed as f
    from phase3 import thermal

    from .baseline import digest, measure
    from .exposure import Guard
    from .probe import observe, order
    from .stability import deviations

    key, seed, data, keep, n, first = opening(b, item, src)
    state = first
    if method in ("layout", "offset"):
        from .bands import Layout

        guard = Layout(order(state[5][0]), method)
    else:
        guard = (
            Guard(order(state[5][0]), "weak")
            if method in ("guard", "guardlag")
            else None
        )
    previous = None
    light = []
    frozen = 0
    actions = 0
    start = n
    baseline = thermal.sample()
    marks = []
    for i in range(n):
        pos = 32 * i
        count = min(32, item["frames"] - pos)
        if method in SHIFTS:
            from .timing import shift_packet_inputs

            with shift_packet_inputs(g, SHIFTS[method]):
                state, y, timing = measure(b, state, data, pos, mode, g)
            intervention = dict(actions=0, shift=SHIFTS[method])
        elif guard is None:
            state, y, timing = measure(b, state, data, pos, mode, g)
            intervention = dict(actions=0)
        else:
            t = time.perf_counter()
            guard.reset(order(state[5][0]))
            if method == "guardlag":
                from .timing import shift_packet_inputs

                with shift_packet_inputs(g, 1), observe(True, guard):
                    state, y, timing = measure(b, state, data, pos, mode, g)
                intervention = dict(**guard.info(), shift=1)
            else:
                with observe(True, guard):
                    state, y, timing = measure(b, state, data, pos, mode, g)
                intervention = guard.info()
            total = 1000 * (time.perf_counter() - t)
            timing["front"] += total - timing["ms"]
            timing["ms"] = total
            if intervention["actions"]:
                start = min(start, i)
                actions += int(intervention["actions"])
        if state[0] != (f.START + pos + 32) * FS or not f.exact(first[4], state[4]):
            raise ValueError("State drift")
        used = keep[(keep >= pos) & (keep < pos + count)] - pos
        chosen = y[used]
        np.save(f.ROOT / f"{key}-{i}.npy", chosen, allow_pickle=False)
        f.append(
            "blocks.jsonl",
            dict(
                key=key,
                i=i,
                count=count,
                state=digest(state),
                sha=f.hasharr(y),
                saved=f.hasharr(chosen),
                **timing,
                **intervention,
            ),
        )
        light.extend(y[:count, 2::6, 2::6].mean((1, 2, 3)).tolist())
        frozen += int(previous is not None and np.array_equal(previous, y[0]))
        frozen += int((y[1:count] == y[: count - 1]).all(axis=(1, 2, 3)).sum())
        previous = y[count - 1].copy()
        marks.append(timing["ms"])
        if i % 32 == 0:
            thermal.verify(baseline, thermal.sample())
        if cool:
            time.sleep(cool)
    thermal.verify(baseline, thermal.sample())
    summary = deviations(light, np.median(light[:300]))
    result = dict(
        key=key,
        seed=seed,
        method=method,
        blocks=n,
        pcm=item["pcm"],
        image=item["image"],
        start_block=start,
        actions=actions,
        frozen=frozen,
        ms=float(np.median(marks)),
        frames=len(light),
        **summary,
    )
    f.append("cases.jsonl", result)
    print(key, method, n, round(result["ms"], 1), frozen, actions, result["dark_ticks"])
    return n


def prompts(speaking, quiet, variant):
    """Keep the articulation cues and every other word unchanged."""
    phrase = {"fixed": "fixed-camera", "waist": "waist-up"}[variant]
    if (
        speaking.count(" an upper-body video call") != 1
        or quiet.count(" upper-body video call") != 1
    ):
        raise ValueError("The source prompts have changed")
    return (
        speaking.replace(" an upper-body video call", f" a {phrase} video call"),
        quiet.replace(" upper-body video call", f" {phrase} video call"),
    )


def backend(method, steps):
    import fixed as f
    from realtime.gpu import avatarforever as worker
    from unittest.mock import patch

    if method not in ("fixed", "waist"):
        return f.start(teacher_only=steps == 4)
    speaking, listening = prompts(worker.PROMPT, worker.QUIET_PROMPT, method)
    with patch.multiple(worker, PROMPT=speaking, QUIET_PROMPT=listening):
        return f.start(teacher_only=True)


def main():
    import fixed as f
    import torch
    from phase4.deferred import install

    from .baseline import engine, measure, pose, solver

    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--cool", type=float, default=0.22)
    args = parser.parse_args()
    src = f.ROOT.parent / args.source
    roster = panel(src)
    if args.pilot:
        roster = roster[:1]
    steps, mode = METHODS[args.method]
    split = mode == "fast"
    f.write("protocol.json", {**vars(args), "roster": roster})
    b = backend(args.method, steps)
    with torch.inference_mode(), solver(b, steps):
        h, _, _ = pose(b, "call02", 313743)
        g = engine(b, (), 16 if split else 32, serial=split and steps == 4)
        if split:
            install(g)
            g.defer_prefix = True
        measure(b, h, pad(pcm(src, roster[0])), 0, mode, g)
        torch.cuda.reset_peak_memory_stats()
        blocks = sum(render(b, g, r, src, args.method, mode, args.cool) for r in roster)
        f.write(
            "complete.json",
            dict(
                blocks=blocks,
                cases=len(roster),
                peak=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
            ),
        )


if __name__ == "__main__":
    main()
