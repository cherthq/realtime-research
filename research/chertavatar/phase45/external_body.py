"""Secondary shoulder and exposure check on fixed public samples. See EXTERNAL.md."""

import argparse
import json
from multiprocessing import get_context

from .external import pcm
from .external_read import read, samples
from .intervals import write
from .posture import measure, visible


def frames(n, available, light):
    """Keep the native grid intact, inserting holes only for display drops."""
    it = iter(available)
    for i in range(0, n, 4):
        rgb = None
        if visible(i):
            t, rgb = next(it)
            while t < i:
                t, rgb = next(it)
            if t != i:
                raise ValueError(f"Missing public frame at {i}")
            light.append(dict(t=t, light=float(rgb[2::6, 2::6].mean())))
        if i % 8 == 0:
            yield i, rgb
    for t, _ in it:  # Force sample integrity checks through the final block.
        if t >= n or t % 4 == 0:
            raise ValueError("Unexpected sample after final tick")


def collect(args):
    src, asset, item, blocks = args
    levels = []
    key = item["key"]
    stream = frames(item["frames"], samples(src, item, blocks, True), levels)
    motion = measure(src.name, key, pcm(asset, item), stream)
    light = [dict(key=key, **row) for row in levels]
    print(key, len(motion), len(light), flush=True)
    return light, motion


def main():
    from inputs import ROOT

    parser = argparse.ArgumentParser()
    parser.add_argument("job")
    a = parser.parse_args()
    src = ROOT.parent / a.job
    cases = list(read(src))
    with get_context("spawn").Pool(min(2, len(cases))) as pool:
        results = list(pool.imap(collect, [(src, *d) for d in cases]))
    for i, part in enumerate(["light", "motion"]):
        write(ROOT / f"{part}.csv", (row for pair in results for row in pair[i]))
    (ROOT / "complete.json").write_text(
        json.dumps(dict(job=a.job, cases=len(results), measure="body")) + "\n"
    )


if __name__ == "__main__":
    main()
