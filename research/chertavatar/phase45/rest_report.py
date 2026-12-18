"""Check silent-only decisions, compare both detector views and apply fixed thresholds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .rest import POLICIES
from .tables import lines, save


def audit(root, job="rest01", reference="rawfour01"):
    src = root / job
    control = root / reference
    cfg = json.loads((src / "protocol.json").read_text())
    old = json.loads((control / "protocol.json").read_text())
    people = cfg["portraits"].split(",")
    arms = cfg["arms"]
    if (
        not all(cfg[k] == old[k] for k in ["steps", "blocks", "pcm", "seed"])
        or cfg["steps"] != 4
        or cfg["blocks"] != 24
    ):
        raise ValueError("Changed profile or PCM")
    if not (src / "complete.json").exists() or not (control / "complete.json").exists():
        raise ValueError("Incomplete job")
    checks = [x for x in lines(control / "guards.jsonl") if x["portrait"] in people]
    if lines(src / "guards.jsonl") != checks or len(checks) != len(people):
        raise ValueError("Wrong reference order")
    expected = {(k, i) for k in people for i in range(24)}

    def index(rows):
        result = {(r["portrait"], r["i"]): r for r in rows}
        if set(result) != expected or len(rows) != len(expected):
            raise ValueError("Incomplete arm")
        return result

    base = index(
        [
            r
            for r in lines(control / "blocks.jsonl")
            if r["method"] == "fast" and r["portrait"] in people
        ]
    )
    variants = lines(src / "blocks.jsonl")
    ref = index([r for r in variants if r["method"] == "plain"])
    for arm in arms:
        v = index([r for r in variants if r["method"] == arm])
        for key in people:
            affected = 0
            for t in range(24):
                b, y, z = (d[key, t] for d in (base, v, ref))
                if b["sha"] != z["sha"] or z["state"] != b["state"]:
                    raise ValueError("Reference identity failed")
                if y["state"][:4] != b["state"][:4] or y["state"][-1] != b["state"][-1]:
                    raise ValueError("Wrong prompt, random state or audio")
                for r, s in zip(y["reads"], z["reads"], strict=True):
                    if r["policy"] != arm or (r["peak"], r["profile"]) != (
                        s["peak"],
                        s["profile"],
                    ):
                        raise ValueError("Different input")
                    eligible = r["profile"] == "quiet" and r["peak"] <= 2
                    if r["signed"] != (4 * sum(POLICIES[arm]) if eligible else 0):
                        raise ValueError("Intervention leaked into speech")
                    affected += int(r["signed"] != 0)
                if not affected and (y["sha"] != b["sha"] or y["state"] != b["state"]):
                    raise ValueError("Divergence before first treatment")
            if (affected > 0) != (arm != "plain"):
                raise ValueError("Missing or unexpected update")
            vals = [v[key, i] for i in range(24)]
            yield dict(
                key=key,
                arm="q" + arm,
                packets=48,
                treated=affected,
                same_rgb=sum(y["sha"] == base[key, y["i"]]["sha"] for y in vals),
                same_state=sum(y["state"] == base[key, y["i"]]["state"] for y in vals),
                p50=np.median([r["ms"] for r in vals]),
                missed=sum(r[k] > 640 for r in vals for k in ("front", "back")),
            )


def readout(root, setup, group="rest"):
    face = pd.read_csv(root / ("behavior_" + group) / "behavior.csv").set_index(
        ["key", "arm", "mirror"]
    )
    moves = pd.read_csv(root / ("movement_" + group) / "movement.csv")
    moves = moves[moves.clock == "display"].set_index(["key", "arm"])
    if face.index.has_duplicates or moves.index.has_duplicates:
        raise ValueError("Ambiguous readout")
    for r in setup.itertuples():
        key, arm = r.key, r.arm
        m, n = moves.loc[(key, arm), :], moves.loc[(key, "qplain"), :]
        for flip in (0, 1):
            a = face.loc[(key, "qplain", flip), :]
            b = face.loc[(key, arm, flip), :]
            if (
                a.sustained_ms <= 0
                or b.speech_n != a.speech_n
                or b.quiet_n != a.quiet_n
            ):
                raise ValueError("Not comparable")
            data = dict(
                reduction=1 - b.sustained_ms / a.sustained_ms,
                baseline_ms=a.sustained_ms,
                treated_ms=b.sustained_ms,
                swing_ms=b.quiet_swing_ms - a.quiet_swing_ms,
                low_pp=2.5 * (b.speech_low_ms - a.speech_low_ms) / a.speech_n,
                lid_ms=b.half_lid - a.half_lid,
                **{
                    k: m[k] / n[k]
                    for k in ("net8", "net32", "net64", "block_err_p95", "half_err_p95")
                },
            )
            if not np.isfinite(list(data.values())).all():
                raise ValueError("Invalid denominator")
            passed = (
                r.missed == 0
                and data["reduction"] >= 0.10 - 1e-8
                and data["swing_ms"] <= 200
                and data["low_pp"] <= 3
                and data["lid_ms"] <= 200
                and all(0.95 <= data[k] <= 1.15 for k in ("net8", "net32", "net64"))
                and max(data["block_err_p95"], data["half_err_p95"]) <= 1.15
            )
            yield dict(key=key, arm=arm, mirror=flip, passed=int(passed), **data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    setup = pd.DataFrame(audit(a.root))
    data = pd.DataFrame(readout(a.root, setup))
    if set(data.key) != {"call02", "call07"} or set(data.arm) != {
        "q" + arm for arm in POLICIES
    }:
        raise ValueError("Missing comparison")
    rank = data.groupby("arm")[["passed", "reduction"]].min().reset_index()
    ok = rank[rank.passed == 1].sort_values(
        ["reduction", "arm"], ascending=[False, True]
    )
    controls = {"qreverse", "qdisplace"}
    win = ok[~ok.arm.isin(controls)]
    control = ok[ok.arm.isin(controls)]
    winner = None
    if len(win) and (
        not len(control) or win.iloc[0].reduction > control.iloc[0].reduction
    ):
        winner = win.iloc[0].arm
    save(a.out / "rest_setup.csv", setup)
    save(a.out / "rest.csv", data)
    print(rank.to_string(index=False))
    print("Selected", winner)


if __name__ == "__main__":
    main()
