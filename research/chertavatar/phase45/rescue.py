"""Paired, closed-loop branches started before a failure or control window.

Select variants on the first event only. Every branch has to reproduce the
reference until the first intervention. Thereafter its inputs include only
its own previous outputs. Log waveform alignment and the unmodified random
stream on every step. Hold context, scheduler and number of steps fixed.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from .exposure import RULES
from .horizon import CYCLE
from .illumination import EXTRA, construct, setup
from .initialization import INTERVENTIONS, Start
from .preview import Inspect, METHODS as PREVIEW


def sections(items, n):
    spans = []
    for item in items:
        first, last = map(int, item.split(":"))
        if not (0 <= first < last < n):
            raise ValueError("Need a successor boundary for each item")
        if any(first < b and a < last for a, b in spans):
            raise ValueError("Overlapping regions")
        spans.append((first, last))
    return sorted(spans)


def accepted(src, who, i, state, expected, sha, identical):
    from .baseline import digest

    if identical and (sha != src or digest(state) != digest(expected)):
        raise ValueError(("Nonrepeatable branch", who, i))
    a, b = digest(state), digest(expected)
    # Everything but the updated video is determined by the same input.
    if a[:6] + a[7:] != b[:6] + b[7:]:
        raise AssertionError(("Nonvisual intervention", who, i))


def read(folder):
    config = json.loads((Path(folder) / "protocol.json").read_text())
    counts = json.loads((Path(folder) / "complete.json").read_text())
    seen = set()
    records = []
    for line in (Path(folder) / "scores.jsonl").read_text().splitlines():
        item = json.loads(line)
        key = (item["arm"], item["start"], item["i"])
        if key in seen or not all(len(item[k]) == 32 for k in ("light", "move")):
            raise ValueError("Duplicate or corrupt window")
        seen.add(key)
        records.append(item)
    if len(records) != counts["samples"] or seen != {
        (arm, a, i)
        for a, b in config["ranges"]
        for arm in config["arms"]
        for i in range(a, b)
    }:
        raise ValueError("Missing windows")
    return config, records


def record(f, name, start, i, y, last_rgb, obs, arm, sha, target):
    im = y[:, 2::6, 2::6].astype(np.int16)
    prev = last_rgb if last_rgb is not None else im[:1]
    mv = np.abs(np.diff(np.concatenate([prev, im]), axis=0)).mean((1, 2, 3))
    f.append(
        "scores.jsonl",
        dict(
            arm=name,
            start=start,
            i=i,
            sha=sha,
            exact=int(sha == target),
            light=im.mean((1, 2, 3)).round(3).tolist(),
            move=mv.round(4).tolist(),
            ms=obs["ms"],
            front=obs["front"],
            back=obs["back"],
            **arm,
        ),
    )
    return im[-1:].copy()


def main():
    import fixed as f
    import torch

    from phase3 import thermal

    from .baseline import measure, solver
    from .boundary import restore
    from .probe import observe, order, reference, tools

    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("--slices", nargs="+", default=["4:10", "56:67", "104:116"])
    p.add_argument(
        "--arms",
        nargs="+",
        choices=[*RULES, *EXTRA, *INTERVENTIONS, *PREVIEW],
        default=list(RULES),
    )
    p.add_argument("--cool", type=float, default=0.32)
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    if len(set(a.arms)) != len(a.arms) or "plain" not in a.arms:
        raise ValueError("Paired control required")
    source = f.ROOT.parent / a.source
    cfg, x, log = reference(source)
    ranges = sections(a.slices, len(log))
    mid = cfg["mode"] == "fast"
    origin = float(np.median([p["light"] for p in log[:CYCLE]]))
    f.write(
        "protocol.json",
        dict(
            **vars(a),
            ranges=ranges,
            origin=origin,
            mode=cfg["mode"],
            portrait=cfg["portrait"],
            pcm=cfg["pcm"],
        ),
    )
    b = f.start()
    total = 0
    with torch.inference_mode(), solver(b, 4):
        projection = setup(b, cfg["portrait"], a.arms)
        g, base = tools(b, cfg, x)
        anchor = order(base[5][0])
        opening = (
            np.load(source / "start.npy", allow_pickle=False)
            if set(a.arms).intersection(PREVIEW)
            else None
        )
        before = thermal.sample()
        rng = random.Random(20261217)
        for start, last in ranges:
            # The original successor is used only to verify branches afterwards.
            states = {
                j: restore(source, j, base[4], log[j]) for j in range(start, last + 1)
            }
            variants = list(a.arms)
            rng.shuffle(variants)
            for name in variants:
                if name in PREVIEW:
                    guard = Inspect(anchor, opening, name)
                elif name in INTERVENTIONS:
                    guard = Start(name)
                else:
                    guard = construct(anchor, name, projection)
                edited = 0
                state = states[start]
                last_rgb = None
                for i in range(start, last):
                    guard.reset(order(state[5][0]))
                    ctx = (
                        guard.during(mid)
                        if name in INTERVENTIONS or name in PREVIEW
                        else observe(mid, guard)
                    )
                    with ctx:
                        state, y, obs = measure(b, state, x, i * 32, cfg["mode"], g)
                    arm = guard.info()
                    edited += arm["actions"]
                    sha = f.hasharr(y)
                    accepted(
                        log[i]["sha"], name, i, state, states[i + 1], sha, edited == 0
                    )
                    last_rgb = record(
                        f, name, start, i, y, last_rgb, obs, arm, sha, log[i]["sha"]
                    )
                    if a.save:
                        np.save(f.ROOT / f"{name}-{i}.npy", y, allow_pickle=False)
                    total += 1
                    if a.cool:
                        time.sleep(a.cool)
                thermal.verify(before, thermal.sample())
                print(start, name, edited, total)
    f.write("complete.json", {"samples": total})


if __name__ == "__main__":
    main()
