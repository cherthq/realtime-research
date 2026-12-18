"""Evaluate the two preselected audio edits. No selection among controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .design import DEVELOPMENT, TRANSFER
from .intervals import bootstrap
from .repair import CUTS, FUTURES, SEED, TRIALS
from .tables import lines, save
from .unheard_report import follow

PICK = {"back": "recode", "front": "tail"}


def load(path, side, pilot):
    people = DEVELOPMENT[:1] if pilot else TRANSFER
    cfg = json.loads((path / "protocol.json").read_text())
    meta = json.loads((path / "complete.json").read_text())
    if (
        cfg["seed"] != SEED
        or tuple(cfg["cuts"]) != CUTS
        or tuple(cfg["modes"]) != TRIALS[side]
        or cfg["side"] != side
        or tuple(cfg["people"]) != people
        or tuple(meta["people"]) != people
        or not meta["verified"]
        or meta["side"] != side
        or cfg["pilot"] != pilot
        or len(set(cfg["pcm"])) != 4
        or len(set(cfg["follow"])) != 4
    ):
        raise ValueError("Protocol mismatch")
    if side == "front":
        banks = lines(path / "banks.jsonl")
        if (
            tuple(x["portrait"] for x in banks) != people
            or len({x["size"] for x in banks}) != 1
        ):
            raise ValueError("Unaccounted silent donor")
    names = {f"{p}-{s}" for p in people for s in range(1 if pilot else 4)}
    expected = {
        (n, ms, future, mode)
        for n in names
        for ms in CUTS
        for future in FUTURES
        for mode in TRIALS[side]
    }
    records = lines(path / "branches.jsonl")
    rows = {(d["id"], d["cut"], d["future"], d["mode"]): d for d in records}
    if (
        set(rows) != expected
        or len(rows) != len(records)
        or meta["count"] != len(records)
        or len({d["file"] for d in records}) != len(records)
    ):
        raise ValueError("Unexpected trial set")
    for (name, ms, future, mode), d in rows.items():
        base = rows[name, ms, future, "full"]
        alt = rows[name, ms, future, "heard"]
        seed = rows[name, CUTS[0], future, "full"]
        sound = cfg["follow"][(int(name.split("-")[1]) + 1) % 4]
        if (
            d["side"] != side
            or abs(d["total"] - d["packet"] - d["repair"]) > 0.002
            or d["repair"] < 0
            or d["packet"] <= 0
            or (future == "next" and d["follow"] != sound)
            or d["follow"] != base["follow"]
            or any(base[k] != seed[k] for k in ("after", "new", "previous"))
            or any(
                d[k] != rows[name, ms, "idle", mode][k]
                for k in ("previous", "video", "pcm", "audio", "kv", "cue")
            )
        ):
            raise ValueError("Mismatched trace")
        if mode == "heard":
            continue
        if (
            any(d[k] != base[k] for k in ("previous", "video", "cue"))
            or d["pcm"] != (base if mode in ("archive", "full") else alt)["pcm"]
            or mode not in ("full", "flush", "late")
            and d["audio"] != alt["audio"]
            or mode in ("full", "recode")
            and d["kv"] != base["kv"]
            or mode == "oracle"
            and d["kv"] != alt["kv"]
        ):
            raise ValueError("Unexpected state mutation")
    t = pd.read_csv(path / "tracks.csv")
    data = {}
    if set(t.file) != {d["file"] for d in records} or set(t.mirror) != {0, 1}:
        raise ValueError("Missing movie")
    for k, q in t.groupby(["file", "mirror"]):
        if not np.array_equal(q.tick, np.arange(-1, 16)):
            raise ValueError("Lost frame")
        data[k] = q[["gape", "cx", "cy", "size"]].to_numpy(float)
    scores = []
    for name in sorted(names):
        for ms in CUTS:
            for future in FUTURES:
                branches = {m: rows[name, ms, future, m] for m in TRIALS[side]}
                for mirror in (0, 1):
                    sets = {k: data[z["file"], mirror] for k, z in branches.items()}
                    ref = sets["heard"][1:11, 0]
                    ok = np.isfinite(np.stack([q[1:11, 0] for q in sets.values()])).all(
                        axis=0
                    )
                    for mode, d in branches.items():
                        scores.append(
                            dict(
                                side=side,
                                portrait=name.split("-")[0],
                                song=name.split("-")[1],
                                cut=ms,
                                future=future,
                                mirror=mirror,
                                mode=mode,
                                repair=d["repair"],
                                total=d["total"],
                                added=int(
                                    d["total"] > 640 >= branches["full"]["total"]
                                ),
                                **follow(sets[mode], ref, ok, offset=1),
                            )
                        )
    return pd.DataFrame(scores)


def matched(diff):
    if len(diff) == 1:
        return diff.iloc[0], np.nan, np.nan
    return tuple(a[0] for a in bootstrap(diff.to_numpy()[:, None]))


def results(data):
    metrics = ["mae", "open_ms", "change", "head", "mouth"]
    for (side, future, view), t in data.groupby(["side", "future", "mirror"]):
        pivot = t.groupby(["mode", "portrait"])[metrics].mean()
        base = pivot.loc["full"]
        if (
            not np.isfinite(pivot.to_numpy()).all()
            or (base[["mae", "head", "mouth"]] <= 0).any().any()
        ):
            raise ValueError("Undefined contrast")
        for mode in TRIALS[side]:
            scores = pivot.loc[mode]
            a = t[t["mode"] == mode]
            med, lo, hi = matched(scores.mae / base.mae)
            opened = (scores.open_ms - base.open_ms).median()
            head = (scores["head"] / base["head"]).median()
            jump = (scores.mouth / base.mouth).median()
            min_rate = a.groupby("portrait").coverage.mean().min()
            late = a.added.sum()
            gate = (
                len(scores) == len(TRANSFER)
                and min_rate >= 0.95
                and not late
                and head <= 1.15
                and jump <= 1.15
                and (
                    med <= 0.90 and hi < 1 and opened <= 40
                    if future == "idle"
                    else med <= 1.05 and opened >= -40
                )
            )
            yield dict(
                side=side,
                future=future,
                mirror=view,
                mode=mode,
                selected=int(PICK[side] == mode),
                portraits=len(scores),
                cases=len(a),
                min_rate=min_rate,
                base_error=base.mae.median(),
                error=scores.mae.median(),
                ratio=med,
                lo=lo,
                hi=hi,
                wins=(scores.mae < base.mae).sum(),
                open_ms=opened,
                base_open=base.open_ms.median(),
                change_delta=(scores.change - base.change).median(),
                head_ratio=head,
                mouth_ratio=jump,
                edit_ms=a.repair.median(),
                packet_p95=a.total.quantile(0.95),
                miss=(a.total > 640).sum(),
                fresh=late,
                qualified=int(gate and PICK[side] == mode),
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--front")
    p.add_argument("--back")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    items = [(side, getattr(a, side)) for side in TRIALS if getattr(a, side)]
    if not items or not a.pilot and len(items) != 2:
        raise ValueError("Both experiments required")
    panel = pd.concat(
        [load(a.root / src, side, a.pilot) for side, src in items], ignore_index=True
    )
    report = pd.DataFrame(results(panel))
    print(report[report.selected.eq(1)].round(4).to_string(index=False))
    if not a.pilot:
        keys = ["side", "portrait", "future", "mirror", "mode"]
        export = panel.groupby(keys, as_index=False)[
            ["mae", "open_ms", "change", "head", "mouth", "total", "repair", "coverage"]
        ].mean()
        save(a.dest / "repair_person.csv", export)
        save(a.dest / "repair_checks.csv", report)


if __name__ == "__main__":
    main()
