"""Project pre-block generator draws offline. No stored images enter the predictor."""

import argparse
import json

import numpy as np

from .intervals import write
from .noise_axis import basis, scan


def main():
    import torch
    import fixed as f
    from .baseline import solver
    from .photometry import calibrate

    p = argparse.ArgumentParser()
    p.add_argument("pairs", nargs="+")
    a = p.parse_args()
    b = f.start()
    results = []
    seen = set()
    with torch.inference_mode(), solver(b, 4):
        for pair in a.pairs:
            base, guarded = pair.split(":")
            check = []
            for job in (base, guarded):
                folder = f.ROOT.parent / job
                cfg = json.loads((folder / "protocol.json").read_text())
                status = json.loads((folder / "complete.json").read_text())
                states = np.load(folder / "states.npy", allow_pickle=False)
                if (
                    status.get("recorded") != f.hasharr(states)
                    or cfg["guard"] != ("plain" if job == base else "weak")
                    or cfg["mode"] != "fast"
                    or cfg["steps"] != 4
                    or cfg["style"]
                ):
                    raise ValueError("Unexpected inputs for random draw audit")
                check.append(
                    (cfg["portrait"], cfg["seed"], cfg["pcm"], status["recorded"])
                )
            if check[0] != check[1] or base in seen:
                raise ValueError("Nonmatching or duplicate pair")
            seen.add(base)
            src = f.ROOT.parent / base
            records = [
                json.loads(x) for x in (src / "blocks.jsonl").read_text().splitlines()
            ]
            if [r["i"] for r in records] != list(range(1407)):
                raise ValueError("Missing untreated colors")
            axes = basis(calibrate(b, cfg["portrait"]))
            rows = scan(
                src, records, axes, b.dtype, b.device, states=torch.from_numpy(states)
            )
            results.extend(
                dict(job=base, key=cfg["portrait"], seed=cfg["seed"], **row)
                for row in rows
            )
            print(base, len(rows))
    write(f.ROOT / "draws.csv", results)
    f.write("complete.json", {"pairs": a.pairs, "codes": len(results)})


if __name__ == "__main__":
    main()
