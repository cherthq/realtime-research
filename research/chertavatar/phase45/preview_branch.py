"""Can a genuinely edited midpoint be restored after another continuation?"""

import argparse
import json

import numpy as np

from .preview import Inspect, LIMITS
from .rescue import read


def main():
    import fixed as f
    import torch
    from phase3 import thermal
    from phase3.engine import Renderer

    from .baseline import digest, solver
    from .boundary import restore
    from .probe import order, reference, tools
    from .repair_trials import after

    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("short")
    p.add_argument("new")
    p.add_argument("arm", choices=LIMITS)
    a = p.parse_args()
    source = f.ROOT.parent / a.source
    cfg, sound, trace = reference(source)
    _, short = read(f.ROOT.parent / a.short)
    new = f.ROOT.parent / a.new
    protocol = json.loads((new / "protocol.json").read_text())
    result = [json.loads(v) for v in (new / "blocks.jsonl").read_text().splitlines()]
    if (
        not (new / "complete.json").exists()
        or len(trace) != len(result)
        or not all(
            cfg[k] == protocol[k] for k in ("portrait", "seed", "steps", "pcm", "mode")
        )
        or protocol["guard"] != a.arm
    ):
        raise ValueError("Unmatched trajectory")
    i = next(i for i, r in enumerate(result) if r["actions"])
    expected = result[i]
    if not expected["decisions"][0]["accepted"] or not any(
        row["arm"] == a.arm and row["i"] == i and row["sha"] == expected["sha"]
        for row in short
    ):
        raise ValueError("Expected a previously reproduced edit in the first half")
    f.write("protocol.json", dict(**vars(a), block=i))
    b = f.start()
    with torch.inference_mode(), solver(b, 4):
        g, first = tools(b, cfg, sound)
        opening = np.load(source / "start.npy", allow_pickle=False)
        inspect = Inspect(order(first[5][0]), opening, a.arm)
        initial = restore(source, i, first[4], trace[i])
        before = digest(initial)
        x = sound[32 * i * f.FS : (32 * i + 39) * f.FS]
        follow = x[16 * f.FS :]
        alt = np.zeros_like(follow)
        was_quiet = bool(np.array_equal(alt, follow))
        if was_quiet:
            # The development fault starts in the 128-tick pause. Exercise
            # immediate speech there rather than cancelling nonexistent sound.
            choices = [sound[k * f.FS : (k + 23) * f.FS] for k in range(0, 224, 16)]
            alt = max(choices, key=lambda z: np.mean(z.astype(float) ** 2))
        if np.array_equal(alt, follow):
            raise ValueError("No opposing continuation")
        start = thermal.sample()

        def render(renderer, data, half):
            inspect.reset(None)
            with inspect.during(True, half):
                y = renderer.render(data, 2, None)
            return y, inspect.info()["decisions"][0]

        prefix = None
        results = []
        for order_id in range(2):
            f.put(b, initial)
            r = Renderer(b, engine=g, trim=False)
            (old, decision), ms = f.timed(render, r, x[: 23 * f.FS], 0)
            if decision != expected["decisions"][0] or not decision["accepted"]:
                raise ValueError("No edit on replay")
            h = r.cursor
            current = (after(h), f.hasharr(old))
            if prefix is not None and current != prefix:
                raise ValueError("Changed held prefix")
            prefix = current
            choices = {}
            for name in (
                ("original", "alternate", "original")
                if not order_id
                else ("alternate", "original", "alternate")
            ):
                r.restore(h)
                (img, arm), cost = f.timed(
                    render, r, follow if name == "original" else alt, 1
                )
                record = dict(
                    name=name,
                    rgb=f.hasharr(np.concatenate([old, img])),
                    state=after(r.cursor),
                    decision=arm,
                )
                if (
                    after(h) != current[0]
                    or before != digest(initial)
                    or f.hasharr(old) != current[1]
                ):
                    raise AssertionError("Previously committed part changed")
                if record != choices.setdefault(name, record):
                    raise AssertionError("Continuation failed after a changed branch")
                if name == "original" and (
                    record["rgb"] != expected["sha"] or arm != expected["decisions"][1]
                ):
                    raise AssertionError("Different continuation from the closed loop")
                f.append(
                    "trials.jsonl",
                    dict(**record, order=order_id, front_ms=ms, back_ms=cost),
                )
            if choices["alternate"]["rgb"] == choices["original"]["rgb"]:
                raise AssertionError("Missing interruption")
            results.append(choices)
            del h, r
        if results[0] != results[1]:
            raise AssertionError("Restoration depends on branch order")
        thermal.verify(start, thermal.sample())
        f.write(
            "complete.json",
            dict(
                trials=6, verified=True, first=i, edited=True, original_quiet=was_quiet
            ),
        )


if __name__ == "__main__":
    main()
