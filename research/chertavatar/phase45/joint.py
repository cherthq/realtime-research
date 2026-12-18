"""Four-way check of a single conditioning offset and a fixed exposure adjustment."""

import argparse
import json
from pathlib import Path

import pandas as pd

from . import band_report, external_report, intervals, word_report
from .checks import require
from .posture import LAGS
from .tables import lines, save

NAMES = ("sesplit", "selagone", "seguard", "seguardlag")


def controls(root):
    frames = external_report.audit(root, ["sewhole", *NAMES])
    base = lines(root / "selagone" / "blocks.jsonl")
    rows = lines(root / "seguardlag" / "blocks.jsonl")
    counts = {}
    for a, b in zip(base, rows, strict=True):
        key = a["key"]
        d = counts.setdefault(key, dict(key=key, n=0, same=0, actions=0, before=0))
        require(
            a["key"] == b["key"]
            and a["i"] == b["i"] == d["n"]
            and a["count"] == b["count"]
            and a["shift"] == b["shift"] == 1
            and a["state"][:6] == b["state"][:6]
            and a["state"][7:] == b["state"][7:],
            "Unexpected conditioning state",
        )
        same = a["sha"] == b["sha"] and a["state"] == b["state"]
        d["actions"] += b["actions"]
        if d["actions"] == 0:
            require(same, "Unmatched prefix")
            d["before"] += 1
        d["same"] += int(same)
        d["n"] += 1
    return frames, pd.DataFrame(counts.values())


def speech(t):
    require(set(t.job) == set(NAMES) and len(t) == 320, "Wrong four-way roster")
    z = word_report.observations(t)
    for base, test in [
        ("sesplit", "selagone"),
        ("sesplit", "seguardlag"),
        ("seguard", "seguardlag"),
    ]:
        yield from word_report.pair(z, NAMES, base, test, "joint")
    keys = word_report.KEYS
    support = word_report.roster(z).eq("ok").all(axis=1)
    for metric in ("abs_lag", "distance"):
        p = z.pivot(index=keys, columns="job", values=metric)[support]
        r = (p.seguardlag - p.seguard) - (p.selagone - p.sesplit)
        d = r.groupby("key").median()
        m, low, h = (a[0] for a in intervals.bootstrap(d.to_numpy()[:, None]))
        yield dict(
            panel="interaction",
            base="selagone - sesplit",
            test="seguardlag - seguard",
            clips=len(r),
            cases=len(d),
            metric=metric,
            estimate=m,
            lower=low,
            upper=h,
            larger=sum(d > 0),
            tied=sum(d == 0),
            smaller=sum(d < 0),
        )


def decision(arms, q, paired, clock, face):
    t = paired[(paired.test == "seguardlag") & (paired.panel == "joint")]
    x = t[t.metric == "abs_lag"]
    y = t[t.metric == "distance"]
    k = clock.set_index("job")
    timing = bool(
        len(x) == len(y) == 2
        and x.estimate.le(-20).all()
        and x.upper.le(0).all()
        and y.estimate.le(0).all()
        and k.loc[list(NAMES), "calibrated"].all()
        and k.loc["seguardlag", "scored"]
        >= k.loc[["seguard", "sesplit"], "scored"].max()
    )
    b, a = [arms[arms.method == m].set_index("key") for m in ("guard", "guardlag")]
    require(
        len(a) == 20 and a.index.equals(b.index) and a.index.is_unique, "Missing inputs"
    )
    light = ["dark_ticks", "black_ticks", "late", "jump_ticks", "frozen"]
    d = {f: int((a[f] - b[f]).sum()) for f in light}
    d["musiq"] = (a.musiq - b.musiq).median()
    stable = all(d[f] <= 0 for f in light) and d["musiq"] > -1
    movement = True
    for n in LAGS:
        r = q[q.lag == n]
        require(len(r) == 20 and r.key.is_unique, "Missing motion")
        ratio = pd.to_numeric(r.ratio[r.ratio.ne("")]).dropna()
        d["n" + str(n)] = len(ratio)
        d["r" + str(n)] = ratio.median()
        movement = movement and len(ratio) >= 10 and 0.95 <= ratio.median() <= 1.15
    require(
        len(face) == 40
        and face.test.eq("seguardlag").all()
        and set(face.control) == {"sesplit", "seguard"}
        and face.groupby("control").key.nunique().eq(20).all(),
        "Missing face areas",
    )
    use = face.retained == 1
    lost = int(sum(~use))
    pale = int(sum(face.pale_diff.gt(0.1) & use))
    return [
        dict(
            **d,
            timing=timing,
            stable=stable,
            motion=movement,
            incomplete_face_pairs=lost,
            pale_increase=pale,
            numerical=bool(timing and stable and movement and pale == 0),
        )
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    frames, proof = controls(a.root)
    panel = pd.concat([frames[k] for k in ("guard", "guardlag")]).reset_index()
    motion = pd.DataFrame(
        band_report.motion(a.root, ["sewhole", *NAMES], frames, ["guardlag"])
    )
    slices = []
    for job in NAMES:
        src = a.root / ("words" + job)
        x = pd.read_csv(src / "words.csv")
        cfg = json.loads((src / "complete.json").read_text())
        require(
            x.job.eq(job).all()
            and cfg["job"] == job
            and cfg["scored"] == sum(x.status == "ok"),
            "Unverified sound",
        )
        slices.append(x)
    words = word_report.observations(pd.concat(slices, ignore_index=True))
    joint = pd.DataFrame(speech(words))
    clock = pd.DataFrame(word_report.summary(words))
    faces = pd.read_csv(a.out / "joint_face.csv")
    result = pd.DataFrame(decision(panel, motion, joint, clock, faces))
    for name, t in [
        ("visuals", panel),
        ("openings", proof),
        ("motion", motion),
        ("words", words),
        ("paired", joint),
        ("clock", clock),
        ("decision", result),
    ]:
        save(a.out / f"joint_{name}.csv", t)
    print(result.round(4).to_string(index=False))
    print(
        joint[joint.metric.isin(["abs_lag", "distance"])]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
