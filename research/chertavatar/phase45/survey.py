"""Describe the last completed clean code, without re-running the model.

The first saved point precedes block zero. The last generated block has no
subsequent snapshot. Do not use its RGB as the label for an earlier latent.
Use --first for an early diagnostic with a specified number of boundaries.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from . import boundary, intervals


def main():
    import torch

    from .probe import data, order

    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("--first", type=int)
    a = p.parse_args()
    output = Path(os.environ["CHERT_OUTPUT"])
    root = output / os.environ["CHERT_JOB"]
    src = output / a.source
    cfg = json.loads((src / "protocol.json").read_text())
    n = cfg["blocks"] if a.first is None else a.first
    if not (2 <= n <= cfg["blocks"]) or not cfg.get("boundaries"):
        raise ValueError("Missing boundaries")
    if a.first is None and not (src / "complete.json").exists():
        raise ValueError("Rollout incomplete")
    log = (src / "blocks.jsonl").read_text().splitlines()[:n]
    if len(log) != n:
        raise ValueError("Requested interval incomplete")
    torch.set_num_threads(1)
    first = prev = prior = None
    rows = []
    for i, line in enumerate(log):
        rec = json.loads(line)
        h = boundary.load(src, i, rec)
        now = order(h["previous"][0])
        if i == 0:
            first = now
        else:
            if prior["i"] != i - 1 or prior["clock"] != h["position"]:
                raise RuntimeError("Recorded timing mismatch")
            section = np.array(prior["light"]).reshape(4, 8)
            d = data(prev, now, first)
            for j in range(4):
                rows.append(
                    {
                        "i": i - 1,
                        "code": j,
                        "mean": section[j].mean(),
                        "low": section[j].min(),
                        **{k: v[j].item() for k, v in d.items()},
                    }
                )
        prior, prev = rec, now
    intervals.write(root / "codes.csv", rows)
    result = {**vars(a), "states": n, "rows": len(rows)}
    (root / "complete.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
