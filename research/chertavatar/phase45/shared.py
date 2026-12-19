"""Serially interleave independent state on two fixed 1.28 s release clocks."""

import argparse
import json
import time

from .design import TRANSFER
from .metronome import wait_for

SEED = 314591
CLIPS = ("mixed", "quiet")
PAIRS = list(zip(TRANSFER[::2], TRANSFER[1::2], strict=True))
N = 24
MS = 1280
LONG = 235


def matrix():
    # Which voice on which image and which clock runs first are balanced.
    for j, (a, b) in enumerate(PAIRS):
        priority = (a, b) if j % 2 == 0 else (b, a)
        for r in (0, 1):
            sound = dict(zip((a, b), CLIPS[:: 1 - 2 * r], strict=True))
            for i in (0, 1):
                shift = 640 * ((i + r + j) % 2)
                yield shift, tuple((p, sound[p]) for p in priority)


def plan(shift, order, n):
    if shift not in (0, MS // 2) or n <= 0 or len(order) not in (1, 2):
        raise ValueError("Expected one or two release clocks")
    if len({p for p, _ in order}) != len(order) or len({v for _, v in order}) != len(
        order
    ):
        raise ValueError("Each source must have its own audio and portrait")
    for i in range(n):
        for rank, (who, track) in enumerate(order):
            yield i, rank, who, track, MS * i + rank * shift


def groups(case):
    if case == "short":
        return N, list(matrix())
    pair = next(matrix())[1]
    if case == "long":
        return LONG, [(0, pair)]
    if case in CLIPS:
        return LONG, [(0, tuple(entry for entry in pair if entry[1] == case))]
    raise ValueError(case)


def reference(folder, track, n, digest, method="whole"):
    cfg = json.loads((folder / "protocol.json").read_text())
    if n == N:
        valid = (
            cfg["seed"] == SEED
            and cfg["steps"] == 4
            and cfg["blocks"] == n
            and cfg["pcm"] == digest
            and cfg.get("mixed", False) == (track == "mixed")
            and cfg["modes"].split(",")[-1] == method
            and cfg["width"] == 512
            and cfg["height"] == 384
            and cfg["portraits"].split(",") == list(TRANSFER)
        )
    else:
        valid = (
            cfg["steps"] == 4
            and cfg["case"] == track
            and cfg["seed"] == SEED
            and cfg["pcm"][track] == digest
        )
    if not valid or not (folder / "complete.json").is_file():
        raise ValueError("Need exact solo controls")
    initial = {
        r["portrait"]: r["initial"]
        for r in map(json.loads, (folder / "guards.jsonl").read_text().splitlines())
    }
    rows = {}
    for r in map(json.loads, (folder / "blocks.jsonl").read_text().splitlines()):
        if r["method"] != method:
            continue
        key = (r["portrait"], r["i"])
        if key in rows:
            raise ValueError("Duplicate reference")
        rows[key] = (r["sha"], r["state"])
    if set(rows) != {(p, i) for p in initial for i in range(n)}:
        raise ValueError("Incomplete reference")
    return initial, rows


def main():
    import numpy as np
    import torch
    import fixed as f
    from phase3 import thermal
    from . import baseline as base
    from .sequence import signal

    p = argparse.ArgumentParser()
    p.add_argument("case", choices=["short", "long", *CLIPS])
    p.add_argument("--references", nargs=2)
    a = p.parse_args()
    n, trials = groups(a.case)
    if (a.case in CLIPS) == bool(a.references) or (f.WIDTH, f.HEIGHT) != (512, 384):
        raise ValueError("Use independent references for dual clocks")
    pcm = {}
    for track in CLIPS:
        src = signal(N, track == "mixed")
        pcm[track] = np.concatenate(
            [np.tile(src[: N * 32 * f.FS], (n + N - 1) // N), src[N * 32 * f.FS :]]
        )[: (n * 32 + 7) * f.FS]
    digest = {k: f.hasharr(x) for k, x in pcm.items()}
    if len(set(digest.values())) != 2:
        raise ValueError("Need different voices")
    expected = (
        {}
        if not a.references
        else {
            c: reference(f.ROOT.parent / name, c, n, digest[c])
            for c, name in zip(CLIPS, a.references, strict=True)
        }
    )
    b = f.start()
    f.write(
        "protocol.json",
        dict(**vars(a), seed=SEED, steps=4, pcm=digest, n=n, trials=trials),
    )
    with torch.inference_mode(), base.solver(b, 4):
        before = thermal.sample()
        base.open_portrait(b, "call02", SEED)
        g = base.engine(b, width=32, serial=True)
        torch.cuda.empty_cache()
        count = matched = late = 0
        for k, (shift, order) in enumerate(trials):
            init = {}
            state = {}
            for who, track in order:
                seed = SEED + int(who[-2:]) - 1
                time.sleep(5)
                (h, im, _), elapsed = f.timed(base.pose, b, who, seed)
                init[who] = (seed, b.reference, h[4])
                state[who] = h
                thumb = f.hasharr(im)
                if expected and expected[track][0][who] != thumb:
                    raise ValueError("Changed opening")
                f.append(
                    "guards.jsonl",
                    dict(trial=k, portrait=who, track=track, initial=thumb, ms=elapsed),
                )
                thermal.verify(before, thermal.sample())
            time.sleep(5)
            origin = time.perf_counter() + 0.05
            for i, rank, who, track, target in plan(shift, order, n):
                release = origin + target / 1000
                start = wait_for(release)
                b.seed, b.reference, anchor = init[who]
                state[who], y, stats = base.measure(
                    b, state[who], pcm[track], 32 * i, "whole", g
                )
                torch.cuda.synchronize()
                end = time.perf_counter()
                queue = (start - release) * 1000
                service = (end - start) * 1000
                if b.position != (f.START + 32 * (i + 1)) * f.FS or not f.exact(
                    b.sink, anchor
                ):
                    raise ValueError("Mixed entry state")
                sha, after = f.hasharr(y), base.digest(state[who])
                if expected:
                    if (sha, after) != expected[track][1][who, i]:
                        raise ValueError(f"State diverged at {k=} {who=} {i=}")
                    matched += 1
                overdue = queue + service > MS
                late += int(overdue)
                count += 1
                f.append(
                    "blocks.jsonl",
                    dict(
                        trial=k,
                        shift=shift,
                        rank=rank,
                        i=i,
                        portrait=who,
                        track=track,
                        method="whole",
                        sha=sha,
                        state=after,
                        queue=queue,
                        service=service,
                        ms=stats["ms"],
                        due=target,
                        late=overdue,
                    ),
                )
                if i % 16 == 15 and rank == len(order) - 1:
                    thermal.verify(before, thermal.sample())
            thermal.verify(before, thermal.sample())
            print("complete", k, shift, order, count, late, flush=True)
        final = thermal.sample()
        f.write(
            "complete.json",
            dict(
                samples=count,
                exact=matched,
                late=late,
                peak=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
                delta=thermal.verify(before, final),
                stats=g.stats(),
            ),
        )


if __name__ == "__main__":
    main()
