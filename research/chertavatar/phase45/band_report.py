"""Paired movement, shot, voice and control checks on the registered layout trial."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .external import panel
from .external_report import audit
from .framing import WIDE, framing
from .posture import LAGS
from .public_motion import result, traces
from .tables import save


def motion(root, jobs, frames, names=("guard", "layout", "offset")):
    recorded = {}
    for job, tag in zip(jobs, frames, strict=True):
        source = json.loads((root / job / "protocol.json").read_text())["source"]
        recorded[tag] = traces(root, job, panel(root / source))
    baseline, earlier = recorded["split"]
    for tag in names:
        light, pose = recorded[tag]
        for key, x in baseline.items():
            for k in LAGS:
                metrics = result(
                    x,
                    light[key],
                    earlier[key, k],
                    pose[key, k],
                    float(x[x.index < 300].median()),
                    k,
                )
                yield dict(method=tag, key=key, lag=k, **metrics)


def summary(frames, shots, retention):
    def read(tag, column):
        return shots[tag].query("mirror == 0").set_index("key")[column]

    wide = frames["guard"].index.isin(WIDE)
    out = []
    for method, control in (
        ("layout", "guard"),
        ("layout", "offset"),
        ("offset", "guard"),
    ):
        ref, candidate = frames[control], frames[method]
        d = read(method, "appearance_to_opening") - read(
            control, "appearance_to_opening"
        )
        shift = read(control, "area_delta").abs() - read(method, "area_delta").abs()
        matched = ref.seen.eq(ref.clips) & candidate.seen.eq(ref.clips)
        change = candidate[matched].clear - ref[matched].clear
        metrics = dict(
            reference=control,
            method=method,
            improved=int(d[wide].gt(0).sum()),
            wide_sim=d[wide].median(),
            wide_area=shift[wide].median(),
            other_sim=d[~wide].median(),
            other_area=shift[~wide].median(),
            voice_cases=int(matched.sum()),
            worse=int((change < 0).sum()),
            better=int((change > 0).sum()),
            missing_clips=int((candidate.clips - candidate.seen).sum()),
            d_quality=(candidate.musiq - ref.musiq).median(),
        )
        for col in ("dark_ticks", "black_ticks", "late", "frozen", "jump_ticks"):
            metrics[col] = int((candidate[col] - ref[col]).sum())
        for lag in LAGS:
            sample = retention[
                (retention.method == method) & (retention.lag == lag)
            ].ratio
            tracked = pd.to_numeric(sample.replace("", np.nan), errors="raise").dropna()
            metrics["valid" + str(lag)] = len(tracked)
            metrics["ratio" + str(lag)] = tracked.median()
        out.append(metrics)
    return out


def eligible(table):
    rows = {(r["method"], r["reference"]): r for r in table}
    comp = rows["layout", "guard"]
    return bool(
        comp["improved"] >= 5
        and comp["wide_sim"] > 0.03
        and comp["wide_area"] > 0.03
        and rows["layout", "offset"]["wide_sim"] > 0
        and min(comp["other_area"], comp["other_sim"]) >= -0.02
        and max(comp[c] for c in ("dark_ticks", "black_ticks", "late", "frozen")) <= 0
        and comp["d_quality"] > -1
        and comp["voice_cases"] > 0
        and comp["worse"] <= comp["better"]
        and all(
            comp[f"valid{k}"] >= 10 and 0.95 <= comp[f"ratio{k}"] <= 1.15 for k in LAGS
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("jobs", nargs=5)
    a = p.parse_args()
    frames = audit(a.root, a.jobs)
    if list(frames) != ["whole", "split", "guard", "layout", "offset"]:
        raise ValueError("Expected whole split guard layout offset")
    shots = {
        tag: framing(a.root, job, tag, frame.index)
        for job, (tag, frame) in zip(a.jobs, frames.items(), strict=True)
    }
    motion_cases = pd.DataFrame(motion(a.root, a.jobs, frames))
    results = summary(frames, shots, motion_cases)
    print(pd.DataFrame(results).round(4).to_string(index=False))
    print("Eligible for manual check", eligible(results))
    save(a.out / "band_cases.csv", pd.concat(list(frames.values())[3:]).reset_index())
    save(a.out / "band_shots.csv", pd.concat(list(shots.values())[3:]))
    save(a.out / "band_movements.csv", motion_cases)
    save(a.out / "band_summary.csv", results)


if __name__ == "__main__":
    main()
