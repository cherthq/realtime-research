"""Check short-sequence shoulder displacement with the long-session estimator.

Pair the same displayed endpoints at 320, 1,280 and 2,560 ms. Re-estimate
their displacement directly. This auxiliary check does not change any
threshold on the original 8-, 32- or 64-step integrated flow.
"""

import argparse
import json
from multiprocessing import get_context

import numpy as np

from .design import TRANSFER
from .intervals import write
from .posture import measure


def collect(task):
    from inputs import ROOT

    from .comparison import Movie

    key, title = task
    m = Movie(ROOT, key, title)
    if m.blocks != 24:
        raise ValueError("Expected 24 uncut blocks")

    def windows():
        for i in range(m.blocks):
            y = m.load(i)
            for j in range(2, 32, 8):
                yield 32 * i + j, y[j]

    rows = measure(title, key, m.pcm, windows())
    print(key, title, len(rows), flush=True)
    return rows


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("methods", nargs="+")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    if len(set(a.methods)) != len(a.methods) or not 1 <= a.jobs <= 6:
        raise ValueError("Invalid grid")
    with get_context("spawn").Pool(a.jobs) as pool:
        data = pool.map(collect, [(k, m) for k in TRANSFER for m in a.methods])
    if np.ptp([len(g) for g in data]):
        raise ValueError("Incomplete grid")
    rows = [r for group in data for r in group]
    write(ROOT / "tracks.csv", rows)
    (ROOT / "complete.json").write_text(json.dumps({"rows": len(rows), **vars(a)}))


if __name__ == "__main__":
    main()
