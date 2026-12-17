"""Validate the offline alignment intervention. No timing data are eligible."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .anchor import boundaries
from .continuous import movie_record
from .film_report import sections
from .tables import save


def spans(x, reference):
    a, b = x.dropna(), reference.dropna()
    matched = b.index.intersection(a.index).sort_values()
    if (
        min(len(a), len(b), len(matched)) < 4
        or min(matched) > 250
        or max(matched) < 1500
    ):
        raise ValueError("Insufficient early/late alignment support")
    change = a.loc[matched]
    delta = np.ptp(change.to_numpy())
    gain = np.ptp(b.loc[matched].to_numpy()) - delta
    return dict(
        n_common=len(matched),
        missing=len(b.index.difference(a.index)),
        first=change.index[0],
        last=change.index[-1],
        first_lag=change.iloc[0],
        last_lag=change.iloc[-1],
        change_ms=change.iloc[-1] - change.iloc[0],
        span_ms=delta,
        gain_ms=gain,
        median_abs=change.abs().median(),
    )


def validate(folder):
    d = movie_record(folder)
    cfg = json.loads((folder / "protocol.json").read_text())
    data = (folder / "endpoints.json").read_bytes()
    mode = d["alignment"]
    if (
        any(d[k] != v for k, v in cfg.items())
        or d["frames"] != 2001
        or not (d["fast"] and d["cache"])
        or d["rests"] != 63
        or d["seconds"] != 0.45
        or hashlib.sha256(data).hexdigest() != d["endpoint_sha"]
        or json.loads(data)
        != dict(
            original=[list(q) for q in boundaries(251, 2001, 4, "stock")],
            used=[list(q) for q in boundaries(251, 2001, 4, mode)],
            mode=mode,
        )
    ):
        raise ValueError("Endpoint provenance mismatch")
    return d


def study(root, out, tag, ids, metrics):
    configs = {j: validate(root / j) for j in ids}
    key = ["release", "image", "seed", "wave", "script", "frames"]
    modes = {d["alignment"]: j for j, d in configs.items()}
    if (
        len({tuple(d[k] for k in key) for d in configs.values()}) != 1
        or len(modes) != len(ids)
        or len(modes) < 2
        or "stock" not in modes
    ):
        raise ValueError("Expected matched modes including stock")
    rows, v, s = sections(root, metrics, ids)
    stats = pd.DataFrame(rows).set_index("job")
    control = modes["stock"]
    ref = stats.loc[control]
    offsets = s[s.injected.eq(0)].pivot(index="at", columns="job", values="lag_ms")
    previous = movie_record(root / "vendor03")
    same = configs[control]["movie"] == previous["movie"]
    repeat = all(previous[k] == configs[control][k] for k in key)
    output = []
    for mode, job in modes.items():
        x = stats.loc[job]
        score = spans(offsets[job], offsets[control])
        if not (x["corr"] >= 0.95 and x.delay_ms == 0 and x.offset_controls >= 4):
            raise ValueError("Unexpected audio waveform or weak injection control")
        positive = bool(
            score["span_ms"] <= 80
            and score["gain_ms"] >= 120
            and ref.span_ms == x.span_ms == 240
            and x.offset_controls >= score["n_common"]
        )
        passes = bool(
            positive
            and score["median_abs"] <= 40
            and not score["missing"]
            and float(x.musiq - ref.musiq) >= -1
            and x.black <= ref.black
            and x.dark <= ref.dark
            and x.repeats <= ref.repeats
        )
        output.append(
            dict(
                job=job,
                rule=mode,
                seed=configs[job]["seed"],
                thermal_event=any(configs[job]["thermal"].values()),
                **score,
                offset_control_ms=x.span_ms,
                musiq=x.musiq,
                quality_change=x.musiq - ref.musiq,
                covered=x.scored,
                dark=x.dark,
                black=x.black,
                repeats=x.repeats,
                shift_reduced=positive,
                eligible=passes,
                same_movie=same if repeat and job == control else None,
            )
        )
    save(out / (tag + ".csv"), output)
    save(out / (tag + "_lag.csv"), s)
    save(out / (tag + "_image.csv"), v)
    print(
        pd.DataFrame(output)[
            ["rule", "span_ms", "gain_ms", "median_abs", "quality_change", "eligible"]
        ].to_string(index=False)
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("tag")
    ap.add_argument("--jobs", nargs="+", required=True)
    ap.add_argument("--scores", nargs=2, required=True)
    a = ap.parse_args()
    study(a.root, a.out, a.tag, a.jobs, a.scores)


if __name__ == "__main__":
    main()
