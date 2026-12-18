"""Case-level comparisons on fixed public shots. See CAMERA.md."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .external_report import audit, paired
from .framing import WIDE, framing
from .public_motion import traces
from .external import panel


def summary(frames, shots):
    plain = frames["whole"]
    trial = frames["fixed"]
    full = plain.index.isin(WIDE)

    def obs(k):
        return shots[k].query("mirror == 0").set_index("key")

    def sim(k):
        return obs(k).appearance_to_opening

    drift = obs("whole").area_delta.abs() - obs("fixed").area_delta.abs()
    matched = (trial.seen == plain.clips) & (plain.seen == plain.clips)
    change = trial[matched].clear - plain[matched].clear
    return dict(
        wide_improved=int((drift[full] > 0).sum()),
        wide_delta=float(drift[full].median()),
        wide_over_original=float((sim("fixed") - sim("whole"))[full].median()),
        wide_over_waist=float((sim("fixed") - sim("waist"))[full].median()),
        other_delta=float(drift[~full].median()),
        other_similarity=float((sim("fixed") - sim("whole"))[~full].median()),
        late=int(trial.late.sum()),
        frozen=int(trial.frozen.sum()),
        new_black=int(((trial.black_ticks > 0) & (plain.black_ticks == 0)).sum()),
        musiq=float((trial.musiq - plain.musiq).median()),
        covered=int(matched.sum()),
        lost_more=int((change < 0).sum() - (change > 0).sum()),
    )


def eligible(x):
    return bool(
        x["wide_improved"] >= 5
        and x["wide_delta"] > 0.05
        and min(x["wide_over_original"], x["wide_over_waist"]) > 0
        and min(x["other_delta"], x["other_similarity"]) >= -0.02
        and max(x["late"], x["frozen"], x["new_black"]) == 0
        and x["musiq"] >= -1
        and x["covered"] > 0
        and x["lost_more"] < 2
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("jobs", nargs=3)
    a = p.parse_args()
    frames = audit(a.root, a.jobs)
    if list(frames) != ["whole", "fixed", "waist"]:
        raise ValueError("Supply whole fixed waist in that order")
    shots = {}
    posture = []
    for k, name in zip(frames, a.jobs, strict=True):
        shots[k] = framing(a.root, name, k, frames[k].index)
        source = json.loads((a.root / name / "protocol.json").read_text())["source"]
        _, pose = traces(a.root, name, panel(a.root / source))
        for (who, lag), group in pose.items():
            posture.append(
                dict(
                    key=who,
                    method=k,
                    lag=lag,
                    scheduled=len(group),
                    tracked=int(group.px.count()),
                    median_px=group.px.median() if group.px.notna().any() else np.nan,
                )
            )
    result = summary(frames, shots)
    result["eligible"] = eligible(result)
    tables = dict(
        cases=pd.concat(frames.values()).reset_index(),
        pairs=pd.DataFrame(paired(frames)),
        framing=pd.concat(shots.values()),
        posture=pd.DataFrame(posture),
        gate=pd.DataFrame([result]),
    )
    for name, content in tables.items():
        content.round(7).to_csv(
            a.dest / f"camera_{name}.csv", index=False, lineterminator="\n"
        )
    if not np.isfinite(tables["gate"].astype(float)).all().all():
        raise ValueError("Missing decision cell")
    print(tables["gate"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
