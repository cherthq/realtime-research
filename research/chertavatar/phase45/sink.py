"""Exercise the split renderer with a real local, independently paced reader."""

import argparse
import hashlib
import json
import time

from . import pipe_clock as pc
from .design import TRANSFER
from .horizon import count


def schedule(reference):
    if reference == "longc04":
        return "call04", 127135, 1800
    if reference not in {"mixc" + name[-2:] for name in TRANSFER}:
        raise ValueError("Unknown timing control")
    return "call" + reference[-2:], 384031 + int(reference[-2:]), 300


def read(path):
    return json.loads(path.read_text("utf-8"))


def inputs(folder, name):
    from .horizon import audio
    from .sequence import FS

    who, seed, seconds = schedule(name)
    src = folder.parent / name
    config = read(src / "protocol.json")
    baseline = read(src / "complete.json")
    mixture = seconds == 300
    full = count(900 if mixture else seconds)
    x = audio(full, mixture)
    if not (
        config["portrait"] == who
        and config["seed"] == seed
        and config["blocks"] == baseline["samples"] == full
        and config["mode"] == "fast"
        and config["steps"] == 4
        and config["guard"] == "plain"
        and not config["style"]
        and config["record_rng"]
        and bool(config.get("mixture")) == mixture
        and x.dtype.str == "<i2"
        and x.shape == ((full * 32 + 7) * FS,)
        and config["pcm"] == hashlib.sha256(x.tobytes()).hexdigest()
    ):
        raise ValueError("Unmatched trajectory")
    hashes = [
        json.loads(line) for line in (src / "blocks.jsonl").read_text().splitlines()
    ]
    if len(hashes) != full or any(
        r["i"] != i or r["portrait"] != who for i, r in enumerate(hashes)
    ):
        raise ValueError("Incomplete controls")
    return x, [r["sha"] for r in hashes[: count(seconds)]], baseline["recorded"]


def check_wire(path, data, screen, expected):
    receipt = read(path / "receipt.json")
    records = receipt["packets"]
    if not (
        receipt["audio"] == hashlib.sha256(data.tobytes()).hexdigest()
        and receipt["display"] == screen.hexdigest()
        and len(records) == len(expected) * 2
        and [p["slot"] for p in records] == list(range(len(records)))
        and [p["rgb"] for p in records[1::2]] == expected
    ):
        raise ValueError("Wire output mismatch")


def main():
    from contextlib import ExitStack
    import numpy as np
    import fixed as f
    import torch
    from phase3 import thermal
    from phase3.engine import Renderer
    from phase4.deferred import install
    from . import baseline
    from .metronome import wait_for

    p = argparse.ArgumentParser()
    p.add_argument("--reference", required=True)
    p.add_argument("--heap", choices=("observe", "freeze"))
    args = p.parse_args()
    ref = args.reference
    who, seed, seconds = schedule(ref)
    x, expected, recorded = inputs(f.ROOT, ref)
    n = len(expected)
    f.write(
        "protocol.json",
        dict(
            reference=ref,
            portrait=who,
            seconds=seconds,
            blocks=n,
            seed=seed,
            steps=4,
            heap=args.heap,
            look=7,
            full_pcm=f.hasharr(x),
            period_ms=640,
        ),
    )
    b = f.start()
    with torch.inference_mode(), baseline.solver(b, 4), ExitStack() as shutdown:
        h, _, _ = baseline.pose(b, "call02", seed)
        engine = baseline.engine(b, (), 16, serial=True)
        install(engine)
        engine.defer_prefix = True
        baseline.measure(b, h, x, 0, "fast", engine)
        observer = None
        if args.heap:
            from .heap_observer import capture

            observer = shutdown.enter_context(capture(args.heap, f.append))
        state, initial, _ = baseline.pose(b, who, seed)
        if seconds == 300:
            check = read(f.ROOT.parent / ref / "initial.json")
            if check != dict(rgb=f.hasharr(initial), state=baseline.digest(state)):
                raise ValueError("Initial image or state changed")
        anchor = state[4]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before = thermal.sample()
        screen, rng = hashlib.sha256(), hashlib.sha256()
        rows = []
        with pc.channel(f.ROOT, 2 * n) as (sock, origin):
            if observer:
                from .heap_observer import resident

                rss = resident()
                observer.open(0, origin / 1e9)
            for i, wanted in enumerate(expected):
                f.put(b, state)
                rng.update(state[2].detach().cpu().numpy().tobytes())
                torch.cuda.synchronize()
                both = hashlib.sha256()
                for part in (0, 1):
                    slot = 2 * i + part
                    due = origin + slot * pc.PERIOD
                    pos = slot * 16 * f.FS
                    wait_for(due / 1e9)
                    t = time.perf_counter_ns()
                    if part == 0:
                        renderer = Renderer(b, engine=engine, trim=False)
                        renderer.look = 7
                    # Slice after release, never expose the rest of the waveform.
                    observed = x[pos : pos + 23 * f.FS].copy()
                    y = renderer.render(observed, 2, None)
                    torch.cuda.synchronize()
                    ready = time.perf_counter_ns()
                    if y.shape != (16, 384, 512, 3) or y.dtype != np.uint8:
                        raise ValueError("Wrong frame grid")
                    pixels = memoryview(np.ascontiguousarray(y)).cast("B")
                    sock.sendall(pixels)
                    sock.sendall(memoryview(observed[: 16 * f.FS]).cast("B"))
                    sent = time.perf_counter_ns()
                    both.update(pixels)
                    for j in range(16):
                        if (89 + 16 * slot + j) % 25 != 24:
                            screen.update(pixels[j * pc.FRAME : (j + 1) * pc.FRAME])
                    rows.append(
                        dict(
                            slot=slot,
                            wake=(t - due) / pc.MS,
                            compute=(ready - t) / pc.MS,
                            send=(sent - ready) / pc.MS,
                            active=torch.cuda.memory_allocated(),
                            reserved=torch.cuda.memory_reserved(),
                        )
                    )
                state = f.take(b)
                if (
                    both.hexdigest() != wanted
                    or not f.exact(anchor, state[4])
                    or state[0] != f.FS * (f.START + 32 * (i + 1))
                ):
                    raise ValueError(("Trajectory changed", i))
                del renderer
                if i % 24 == 0 or i == n - 1:
                    print(
                        i + 1,
                        n,
                        round(rows[-2]["compute"], 2),
                        round(rows[-1]["compute"], 2),
                    )
                    thermal.verify(before, thermal.sample())
        if observer:
            observer.close(torch.cuda.memory_allocated())
            f.write("process.json", dict(rss=rss))
        thermal.verify(before, thermal.sample())
        if seconds == 1800 and recorded != rng.hexdigest():
            raise ValueError("Different random stream")
        check_wire(f.ROOT, x[: n * 32 * f.FS], screen, expected)
        f.write("clock.json", rows)
        f.write(
            "complete.json",
            dict(
                samples=n,
                exact=n,
                consumed=True,
                peak=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
                random_checked=seconds == 1800,
            ),
        )


if __name__ == "__main__":
    main()
