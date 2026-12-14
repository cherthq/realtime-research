"""Offline long replay and equal-work resolution checks. Never import in a server."""

import json
import sys

import numpy as np
import torch


def main(width):
    from realtime import geometry

    # Only this dedicated subprocess gets the 24 x 18 experimental grid.
    if "realtime.contracts" in sys.modules:
        raise RuntimeError("Run in an isolated worker before loading the renderer")
    if width == 768:
        geometry.WIDTH, geometry.HEIGHT = 768, 576
    else:
        geometry.WIDTH, geometry.HEIGHT = geometry.dimensions(
            f"{width}x{width * 3 // 4}"
        )
    import fixed as f
    from inputs import cases
    from phase1_control import setup
    from phase1_fast import QuietBank, render, run_case, window
    from phase1_sweep import shifted

    assert (
        f.WIDTH == width
        and f.HEIGHT * 4 == width * 3
        and f.WIDTH % 32 == f.HEIGHT % 32 == 0
    )
    unit = (f.WIDTH // 32) * (f.HEIGHT // 32)
    assert unit in (192, 300, 432)
    old = f.ROOT.parent / "two"
    meta = json.loads((old / "protocol.json").read_text())
    rng = [
        json.loads(line)["rng"]
        for line in (old / "chunks.jsonl").read_text().splitlines()
    ]
    raw = np.fromfile(f.ASSETS / "drift.pcm", dtype="<i2", count=160 * f.FS)
    x = np.pad(np.tile(raw, 96), (0, 7 * f.FS))
    x[200 * 32 * f.FS : 250 * 32 * f.FS] = 0
    assert (
        f.hasharr(x) == meta["audio"]
        and meta["seed"] == 170910
        and meta["who"] == "call07"
    )
    assert len(rng) == 480 and meta["steps"] == 2
    n = 480 if width == 512 else 20
    f.write("protocol.json", dict(meta, n=n, arm="bounded", width=width, unit=unit))
    b = f.start()
    with f.sampler(b, 2):
        h = f.fresh(b, "call07", 170910)
        bank = QuietBank(b)
        size, setup_ms = f.timed(bank.prepare, b, h)
        free, _ = torch.cuda.mem_get_info()
        if free < 4 * 1024**3:
            raise RuntimeError("Insufficient memory reserve")
        print("verified geometry", width, unit, "free MiB", free // 2**20)
        states = {"joint": h, "bounded": h}
        sink = f.clonepair(b.sink)
        counters = {"joint": 0, "bounded": 0}
        verified = 0
        for i in range(n):
            if i % 20 == 0:
                print("block", i, f.check_temp())
            t = i * 32
            observed = window(x, t)
            arms = ["joint", "bounded"] if i < 20 else ["bounded"]
            if i % 2:
                arms.reverse()
            for arm in arms:
                f.put(b, states[arm])
                if width == 512:
                    assert f.hasharr(b.generator.get_state()) == rng[i]
                torch.cuda.reset_peak_memory_stats()
                (out, w), ms = f.timed(render, b, bank, observed, t, arm)
                assert b.position == (89 + t + 32) * f.FS and f.exact(sink, b.sink)
                peak = torch.cuda.max_memory_allocated() / 2**20
                spare = torch.cuda.mem_get_info()[0] / 2**20
                if spare < 3072:
                    raise RuntimeError("Low memory reserve")
                states[arm] = f.take(b)
                key = ("b" if arm == "bounded" else "joint-") + str(i)
                frames = out.frames[::4].copy()
                if width == 512 and arm == "joint":
                    ref = np.load(old / f"b{i}.npy", allow_pickle=False)
                    assert len(ref) in (8, 32)
                    assert np.array_equal(frames, ref[:: len(ref) // 8])
                    verified += 1
                np.save(f.ROOT / key, frames, allow_pickle=False)
                counters[arm] += int(bool(w))
                f.append(
                    "blocks.jsonl",
                    {
                        "i": i,
                        "arm": arm,
                        "ms": ms,
                        "weights": w,
                        "peak_mib": peak,
                        "free_mib": spare,
                        "key": key,
                        "sha": f.hasharr(frames),
                    },
                )
            if i == 0:
                print("first paired block passed", peak, spare)
        f.write(
            "long.json",
            {
                "chunks": n,
                "verified": verified,
                "updates": counters,
                "cache_bytes": size,
                "cache_ms": setup_ms,
            },
        )
        # Same reference opening on both portraits, including the original weak restart.
        for idx, row in enumerate(cases()[:2]):
            initial = setup(b, row)
            for shift in [0, 6, 16, 24]:
                d = shifted(row, shift)
                arms = ["joint", "bounded"]
                if (idx + shift // 2) % 2:
                    arms.reverse()
                run_case(b, bank, initial, d, arms, "scale")
        f.write(
            "complete.json",
            {
                "width": width,
                "chunks": n,
                "seconds": n * 1.28,
                "pairs": 8,
                "release": False,
            },
        )


if __name__ == "__main__":
    with torch.inference_mode():
        main(int(sys.argv[1]))
