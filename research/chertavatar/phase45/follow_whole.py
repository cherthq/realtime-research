"""Recover missing whole-block control pictures with archived hash verification."""

import argparse
import json
import os
import time
from pathlib import Path

from .follow_color import SOUND, store
from .horizon import audio


def main():
    import fixed as f
    import torch

    from phase3 import thermal

    from .baseline import engine, measure, pose, solver

    p = argparse.ArgumentParser()
    p.add_argument("studies", nargs="+", help="Completed paired color probes to match")
    p.add_argument("--cool", type=float, default=0.27)
    a = p.parse_args()
    x = audio(1407)
    if f.hasharr(x) != SOUND:
        raise ValueError("Audio drift")
    items = {}
    for job in a.studies:
        src = f.ROOT.parent / job
        cfg = json.loads((src / "protocol.json").read_text())
        who = cfg["portrait"]
        if (
            who not in ("call04", "call09")
            or cfg["pcm"] != SOUND
            or cfg["mode"] != "fast"
        ):
            raise ValueError("Expected split source")
        ranges = json.loads((src / "complete.json").read_text())["windows"]
        old = Path(os.environ["OLD45"]) / ("longw" + who[-2:])
        proto = json.loads((old / "protocol.json").read_text())
        if (
            proto["mode"] != "whole"
            or proto["guard"] != "plain"
            or proto["style"]
            or any(cfg[k] != proto[k] for k in ("portrait", "seed", "steps", "pcm"))
        ):
            raise ValueError("Different control")
        logs = [
            json.loads(line) for line in (old / "blocks.jsonl").read_text().splitlines()
        ]
        items.setdefault(who, ([], logs))[0].extend(ranges)
    f.write("protocol.json", {"studies": a.studies, "pcm": SOUND, "cool": a.cool})
    counts = {}
    before = thermal.sample()
    b = f.start()
    with torch.inference_mode(), solver(b, 4):
        warm, _, _ = pose(b, "call02", 127135)
        g = engine(b, (), 32)
        measure(b, warm, x, 0, "whole", g)
        for who, (windows, logs) in items.items():
            h, _, _ = pose(b, who, 127135)
            last = max(z for _, z in windows)
            counts[who] = 0
            for i in range(last):
                h, y, _ = measure(b, h, x, i * 32, "whole", g)
                if logs[i]["i"] != i or f.hasharr(y) != logs[i]["sha"]:
                    raise ValueError(("Whole control drift", who, i))
                if any(a <= i < z for a, z in windows):
                    store("whole-" + who, i, y)
                counts[who] += 1
                if i % 50 == 0:
                    print("verified", who, i, flush=True)
                    thermal.verify(before, thermal.sample())
                time.sleep(a.cool)
        f.write(
            "complete.json",
            {"blocks": counts, "counters": thermal.verify(before, thermal.sample())},
        )


if __name__ == "__main__":
    main()
