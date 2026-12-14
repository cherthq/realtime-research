"""Full display-cadence evaluation on unmodified joint rendering with paired postprocessing."""

import argparse
import csv
import sys
import time

import fixed as f
import numpy as np
import torch
from auto_long import template
from phase1_control import setup, window


@torch.inference_mode()
def main(cv_path):
    if cv_path:
        sys.path.append(cv_path)
    import cv2
    from auto_display import Stabilizer
    from auto_screen import metrics

    cv2.setNumThreads(1)
    x, meta = template()
    runs = [("call07", 170911), ("call07", 170912), ("call02", 170912)]
    f.write(
        "protocol.json",
        {
            "runs": runs,
            "audio": meta["audio"],
            "steps": 2,
            "cv": cv2.__version__,
            "release": False,
        },
    )
    b = f.start()
    fields = ["mean", "wall", "lamp", "r", "b"]
    verified = 0
    with f.sampler(b, 2), (f.ROOT / "screen.csv").open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow(
            [
                "label",
                "k",
                "level",
                "extreme",
                "ms",
                *fields,
                *["post_" + k for k in fields],
            ]
        )
        for who, seed in runs:
            setup(b, {"who": who, "seed": seed})
            name = f"{who}-{seed}"
            methods = {"simple": Stabilizer(), "smooth": Stabilizer(smooth=True)}
            prev = -1
            for i in range(480):
                if i % 40 == 0:
                    print(name, i, f.check_temp(), flush=True)
                t = 32 * i
                audio = f.feed(window(x, t), t, 32)
                out, ms = f.timed(f.gen, b, audio)
                rgb = out.frames
                digest = f.hasharr(rgb)
                if seed == 170911:
                    control = np.load(
                        f.ROOT.parent / "a14repeat" / f"joint-{i}.npy",
                        allow_pickle=False,
                    )
                    assert np.array_equal(control, rgb[::4])
                    verified += 1
                latency = dict.fromkeys(methods, 0.0)
                count = 0
                for j, frame in enumerate(rgb):
                    k = t + j
                    if (89 + k) % 25 == 24:
                        continue
                    dt = (k - prev) / 25
                    prev = k
                    before = metrics(frame)
                    parts = [frame]
                    for key, fn in methods.items():
                        start = time.perf_counter()
                        fixed = fn(frame, dt)
                        cost = (time.perf_counter() - start) * 1000
                        latency[key] += cost
                        w.writerow(
                            [
                                name + "-" + key,
                                k,
                                fn.level,
                                int(fn.extreme),
                                cost,
                                *before,
                                *metrics(fixed),
                            ]
                        )
                        parts.append(fixed)
                    if (
                        i % 5 == 2
                        and j in (15, 16)
                        and (j == 16 or (89 + t + 16) % 25 == 24)
                    ):
                        strip = np.hstack(parts)[:, :, ::-1]
                        assert cv2.imwrite(str(f.ROOT / f"{name}-{i // 5}.jpg"), strip)
                    count += 1
                assert f.hasharr(rgb) == digest
                f.append(
                    "blocks.jsonl",
                    {
                        "label": name,
                        "i": i,
                        "ms": ms,
                        "pass": 1,
                        "latency": latency,
                        "frames": count,
                        "sha": digest,
                    },
                )
    f.write("complete.json", {"runs": runs, "checked": verified, "release": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv-path")
    main(**vars(parser.parse_args()))
