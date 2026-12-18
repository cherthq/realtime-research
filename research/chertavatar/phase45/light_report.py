"""Compare the calibrated signal with the unedited anchor and shifted channels."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .illumination import ARMS
from .outcomes import paired
from .selection import rank, choose
from .tables import save


def calibration(data):
    if len(data) != 976 or set(data.source) != {"longtape", "longraw4"}:
        raise ValueError("Expected two complete discovery sets")
    for name, d in data.groupby("source"):
        idx = d.block * 4 + d.code
        if not np.array_equal(idx.to_numpy(), np.arange(488)):
            raise ValueError("Omitted code")
        for key in ["mono", "color", "rotated", "color_rotated", "radius"]:
            x = d[key]
            active = x > (0.27 if key == "radius" else 0.15)
            event = d.dark > 0

            def onset(selector, idx=idx):
                return (
                    int(idx[(idx >= 416) & selector].min())
                    if (selector & (idx >= 416)).any()
                    else None
                )

            yield dict(
                job=name,
                signal=key,
                n=len(x),
                corr=d.loss.rank().corr(x.rank()),
                dark_codes=int(event.sum()),
                detected=int((active & event).sum()),
                alarms_under10=int((active & (d.loss < 0.1)).sum()),
                healthy=int((d.loss < 0.1).sum()),
                declared_code=onset(active),
                event_code=onset(event),
                hits=int(active.sum()),
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--runs", nargs=2)
    p.add_argument("--stress", nargs="+")
    a = p.parse_args()
    save(
        a.out / "projection.csv", calibration(pd.read_csv(a.root / "light01/probe.csv"))
    )
    if a.runs:
        df = pd.DataFrame(paired(a.root, a.runs))
        scores = rank(df, ARMS, ("weak", "turned", "plain"))
        save(a.out / "projected.csv", df.to_dict("records"))
        save(a.out / "projected_rank.csv", scores.to_dict("records"))
        print(scores.round(4).to_string(index=False))
        print("Selected", choose(scores))
    if a.stress:
        save(a.out / "projected_stress.csv", paired(a.root, a.stress))


if __name__ == "__main__":
    main()
