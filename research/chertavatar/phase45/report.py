"""Rebuild public numeric summaries from the private run folders.

The screen, mixed-track confirmation and long studies use separate panels.
No filename, voice, weights, credentials or per-frame landmark tracks are
required in the repository to inspect the aggregate results.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import intervals, tables
from .intervals import DEV, TRANSFER
from .tables import save


def methods(root, group):
    return sorted(pd.read_csv(root / f"behavior_{group}/behavior.csv").arm.unique())


def effects(root, studies):
    for panel, groups, left, right, people in studies:
        for alt in right.split():
            yield from intervals.compare(root, groups.split(), panel, left, alt, people)


def screen_studies(root):
    for role, plain in (
        ("gate1", "devplain"),
        ("eyes1", "eyeplain"),
        ("pose1", "poseplain"),
        ("bend1", "bendplain"),
        ("ctx1", "ctxplain"),
        ("sound", "fresh"),
    ):
        other = methods(root, role)
        other.remove(plain)
        yield role, role, plain, " ".join(other), DEV


def screening(root, specs):
    """Two-portrait screens. Keep the two effects separate for manual review."""
    for panel, groups, plain, trials, people in specs:
        if people != DEV:
            raise ValueError("Expected a discovery panel")
        paths = [
            ("behavior", "behavior", "mirror", 0),
            ("face_report", "faces", "mirror", 0),
            ("movement", "movement", "clock", "display"),
        ]
        fields = [
            "av_corr",
            "quiet_swing_ms",
            "speech_low_ms",
            "quiet_move",
            "speech_move",
            "low_lid",
            "half_lid",
            "blink",
            "below70_400",
            "eyemed",
            "iris_drift",
            "lip_detail",
            "mouth_jerk95",
            "net8",
            "net32",
            "net64",
            "half_err_p95",
            "block_err_p95",
            "half_jerk_p95",
            "block_jerk_p95",
        ]
        series = []
        for prefix, suffix, key, cond in paths:
            y = pd.concat(
                [
                    pd.read_csv(root / f"{prefix}_{g}/{suffix}.csv")
                    for g in groups.split()
                ],
                ignore_index=True,
            )
            t = y.loc[y[key].eq(cond)].set_index(["key", "arm"])
            if t.index.duplicated().any():
                raise ValueError("Repeated score")
            series.append(t[[v for v in fields if v in t]])
        data = pd.concat(series, axis=1, verify_integrity=True)
        for key in DEV:
            for name in [plain, *trials.split()]:
                v = data.loc[(key, name), fields]
                if not np.isfinite(v.values).all():
                    raise ValueError("Incomplete screen")
                yield {"panel": panel, "key": key, "arm": name, **v.to_dict()}


def rhythm(root, jobs, comparisons):
    metrics = (
        "base8",
        "clean8",
        "interior8",
        "motion_edge",
        "motion_interior",
        "clean16",
        "clean32",
        "clean64",
        "head8",
        "head64",
        "quiet_body8",
        "spoken_body8",
        "broad",
        "detail",
        "shifted95",
        "lag_ms",
    )
    ys = [pd.read_csv(root / job / "rhythm.csv") for job in jobs]
    y = pd.concat(ys, ignore_index=True)
    t = y.set_index(["view", "mirror", "arm", "key"])
    if t.index.duplicated().any():
        raise ValueError("Repeated motion trace")
    for panel, _, control, rivals, people in comparisons:
        for arm in rivals.split():
            for view, mirror in (("raw", 0), ("raw", 1), ("display", 0)):
                base, trial = [
                    np.array(
                        [
                            t.loc[(view, mirror, name, key), list(metrics)].values
                            for key in people
                        ],
                        dtype=float,
                    )
                    for name in (control, arm)
                ]
                change = trial - base
                if not np.isfinite(change).all() or (base[:, :12] <= 0).any():
                    raise ValueError("Missing rhythm value")
                change[:, :12] = trial[:, :12] / base[:, :12]
                c, lo, hi = intervals.bootstrap(change)
                for j, metric in enumerate(metrics):
                    if j < 12 and mirror or j >= 12 and view == "display":
                        continue
                    yield {
                        "panel": panel,
                        "control": control,
                        "trial": arm,
                        "view": view,
                        "mirror": mirror,
                        "n": len(people),
                        "metric": metric,
                        "a": np.median(base[:, j]),
                        "b": np.median(trial[:, j]),
                        "effect": "ratio" if j < 12 else "diff",
                        "paired": c[j],
                        "low": lo[j],
                        "high": hi[j],
                    }


def audits(root, jobs):
    for job in jobs:
        frame = pd.read_csv(root / job / "audit.csv")
        for names, df in frame.groupby(["a", "b", "ma", "mb"]):
            if (
                df.duplicated(["key", "i"]).any()
                or len(df) != df.key.nunique() * df.i.nunique()
            ):
                raise ValueError("Missing counterpart")
            row = dict(zip(["ref", "test", "arm_a", "arm_b"], names, strict=True))
            yield {
                **row,
                "n": len(df),
                "people": df.key.nunique(),
                "ref_p50": df["first"].median(),
                "test_p50": df.second.median(),
                "ratio": df["first"].median() / df.second.median(),
                **{k: int(df[k].sum()) for k in ("rgb", "latent", "state")},
            }


def profile(root):
    p = pd.read_csv(root / "profile01/profile.csv")
    if (
        len(p) != 48 * 4 * 11
        or p.n.min() != 6
        or p.n.max() != 6
        or p.duplicated(["layer", "part", "step"]).any()
    ):
        raise ValueError("Incomplete profile")
    for (m, k), batch in p.groupby(["part", "step"]):
        row = {"metric": m, "step": k, "n": 6}
        if batch.ms.notna().all():
            row["total_ms"] = batch.ms.sum()
        else:
            for name in ("rel", "cos", "change", "align"):
                row[name + "_median"] = (
                    batch[name].median() if batch[name].notna().any() else None
                )
        yield row


def exchange(root):
    lines = tables.lines(root / "sound02/candidates.jsonl")
    values = pd.DataFrame(tables.lines(root / "sound02/blocks.jsonl"))
    for row in lines:
        v = values[values.method == row["method"]]
        if (
            len(v) != row["blocks"]
            or len(v) != 24
            or v.duplicated(["portrait", "i"]).any()
        ):
            raise ValueError("Wrong sound sweep")
        yield {k: v for k, v in row.items() if k not in ("peak", "reserved", "warmup")}


def first(root, out):
    pairs = ["whole02", "base05", "base06", "bank01"]
    main, _ = tables.paired(root, pairs)
    save(out / "paired.csv", main)
    save(
        out / "service.csv",
        tables.rates(
            root, [*pairs, "cached01", "prefit01", "bank02", "rawfour01", "rawtwo01"]
        ),
    )
    save(out / "crosscheck.csv", audits(root, ["audit01", "audit02"]))
    save(out / "preempt.csv", tables.recoveries(root, ["repair02", "repair04"]))
    save(out / "profile.csv", profile(root))
    save(out / "reuse.csv", exchange(root))
    save(out / "screens.csv", screening(root, screen_studies(root)))
    studies = [
        (
            "sampler",
            "original raw4 raw2",
            "whole4",
            "whole2 raw4 raw2 split2 guard2",
            TRANSFER,
        ),
        ("decoder", "raw2 original", "raw2", "split2", TRANSFER),
        ("quiet", "gate2", "devplain", "devhold devshift", TRANSFER),
        ("solver", "raw4 raw2", "raw4", "raw2", TRANSFER),
    ]
    save(out / "transfer.csv", effects(root, studies))
    save(out / "sensitivity.csv", rhythm(root, ["rhythm01"], studies))
    save(out / "alignment.csv", tables.alignment(root, ["sync01"]))
    save(out / "frames.csv", tables.frame_quality(root, ["01"]))
    sims = []
    for job in ("short01", "short02", "deadline06", "deadline07", "deadline08"):
        for rec in tables.delivery(pd.read_csv(root / (job + ".csv"))):
            if (
                job.startswith("short")
                and rec["job"].endswith(("plain", "flow0", "fixed0"))
                or job.startswith("deadline")
                and rec["job"] == "rawfour01"
                and rec["mode"] != "recent800"
            ):
                sims.append({"replay": job, **rec})
    save(out / "delivery.csv", sims)


def body_screen(root, out):
    all_arms = methods(root, "bend2")
    all_arms.remove("bplain")
    tests = [("bend2", "bend2", "bplain", " ".join(all_arms), DEV)]
    save(out / "shoulders.csv", screening(root, tests))
    save(out / "shoulder_rhythm.csv", rhythm(root, ["rhythmbend"], tests))
    save(out / "shoulder_detail.csv", effects(root, tests))


def confirm(root, out):
    from . import confirmation as c

    jobs = ["mixwhole", "mixsplit"]
    paired, _ = tables.paired(root, jobs)
    save(out / "repeat.csv", paired)
    save(out / "repeat_rate.csv", tables.rates(root, jobs + ["calfour01"]))
    tests = [
        ("packet", "mixed", "full4", "split4", TRANSFER),
        ("sampler", "mixed mixed2", "split4", "two", TRANSFER),
        ("quiet4", "gatemix", "gplain", "ghold gshift", TRANSFER),
        ("quiet2", "mixed2", "two", "twohold", TRANSFER),
        ("receipt", "ctxmix", "cplain", "cfixed cflow cburst cstall", TRANSFER),
    ]
    save(out / "confirm.csv", effects(root, tests))
    save(out / "confirm_rhythm.csv", rhythm(root, ["rhythmmix"], tests))
    d = c.load(root, "words01")
    save(out / "lips.csv", c.speech(d))
    save(out / "onsets.csv", c.by_recording(d))
    save(out / "lips_paired.csv", c.paired(d, tests))
    save(out / "pcm.csv", c.context(root / "mixctx", root / "mixsplit"))
    scenarios = []
    for label, n in [("mixdelivery01", 3), ("mixdelivery02", 2)]:
        raw = pd.read_csv(root / (label + ".csv"))
        for record in tables.delivery(raw, expected_cases=n):
            scenarios.append({"replay": label, **record})
    save(out / "delivery_repeat.csv", scenarios)


def middle(root, out):
    """Out-of-panel exploration of a 120 ms dispatch lookahead."""
    from . import confirmation as c

    trials = [("middle", "triple", "rplain", "rfixed rflow ronce", TRANSFER)]
    save(out / "middle.csv", effects(root, trials))
    d = c.load(root, "wordsthree")
    save(out / "middle_lips.csv", c.paired(d, trials))
    save(out / "middle_clock.csv", c.context(root / "mixthree", root / "mixsplit"))
    sim = []
    for name, n in [("mid1", 3), ("mid2", 2)]:
        for rec in tables.delivery(
            pd.read_csv(root / (name + ".csv")), expected_cases=n
        ):
            sim.append({"replay": name, **rec})
    save(out / "middle_playout.csv", sim)


def pictures(root, out):
    from . import confirmation as c

    save(out / "sync.csv", tables.alignment(root, ["sync02"]))
    y = list(tables.frame_quality(root, ["02"]))
    save(out / "frames_repeat.csv", y)
    paired = []
    for label, ref in [("01", "whole4"), ("02", "mixwhole:whole")]:
        frame = pd.DataFrame(tables.frame_quality(root, [label]))
        paired.extend(c.paired_quality(frame, ref))
    save(out / "pictures.csv", paired)


def long_runs(root, out, names):
    tables_long = tables.sustained(root, names)
    for name, t in zip(["duration", "cycles", "marks"], tables_long, strict=True):
        save(out / (name + ".csv"), t)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--panels",
        nargs="+",
        choices=("screen", "motion", "mixed", "pictures", "middle"),
        default=["screen"],
    )
    p.add_argument("--long", nargs="+")
    p.add_argument("--branches", nargs="+")
    p.add_argument("--diagnostics", choices=("initial", "full"))
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for panel in args.panels:
        run = {
            "screen": first,
            "motion": body_screen,
            "mixed": confirm,
            "pictures": pictures,
            "middle": middle,
        }
        run[panel](args.root, args.output)
    if args.diagnostics:
        from .diagnostics import first as diagnose

        diagnose(args.root, args.output, extended=args.diagnostics == "full")
    if args.long:
        long_runs(args.root, args.output, args.long)
    if args.branches:
        from .outcomes import paired

        save(args.output / "recover.csv", paired(args.root, args.branches))


if __name__ == "__main__":
    main()
