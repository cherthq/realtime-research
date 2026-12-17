"""Secondary matched checks. Read only complete runs and reject different controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import confirmation, pair, report, tables
from .design import DEVELOPMENT, TRANSFER
from .tables import save


def verify_states(root, source, trial):
    """Compare frozen state and decoded pixels separately, with identical input guards."""
    controls, proof = [], []
    for spec in [source, trial]:
        job, method = spec.split(":")
        tree = root / job
        cfg = json.loads((tree / "protocol.json").read_text())
        info = json.loads((tree / "complete.json").read_text())
        people = set(cfg["portraits"].split(","))
        guards = tables.lines(tree / "guards.jsonl")
        if len(guards) != len(people) or {r["portrait"] for r in guards} != people:
            raise ValueError("Missing reference")
        controls.append(
            (
                [cfg[k] for k in ("steps", "seed", "blocks", "pcm")],
                cfg.get("mixed", False),
                cfg.get("look", 7),
                sorted(guards, key=lambda v: v["portrait"]),
            )
        )
        data = tables.lines(tree / "blocks.jsonl")
        rows = [r for r in data if r["method"] == method]
        index = {(r["portrait"], r["i"]): r for r in rows}
        target = {(k, i) for k in people for i in range(cfg["blocks"])}
        if (
            set(index) != target
            or len(rows) != len(target)
            or info["samples"] != len(data)
        ):
            raise ValueError("Missing images")
        proof.append(index)
    if controls[0] != controls[1]:
        raise ValueError("Different reference or random stream")
    a, b = proof
    return {
        "ref": source,
        "test": trial,
        "n": len(a),
        "people": len({k for k, _ in a}),
        "state": sum(a[k]["state"] == b[k]["state"] for k in a),
        "rgb": sum(a[k]["sha"] == b[k]["sha"] for k in a),
    }


def pictures(root, out, suffix, reference, sync):
    y = pd.DataFrame(tables.frame_quality(root, [suffix]))
    save(out / ("image_" + suffix + ".csv"), confirmation.paired_quality(y, reference))
    save(out / ("audio_" + suffix + ".csv"), tables.alignment(root, [sync]))


def calibrate(root, out):
    tests = [
        ("decoder4", "raw4 cal4", "raw4", "cal4", TRANSFER),
        ("versus_whole", "original cal4", "whole4", "cal4", TRANSFER),
    ]
    matched = verify_states(root, "rawfour01:fast", "calfour01:fast")
    if matched["n"] != matched["state"]:
        raise ValueError("Unexpected intervention in the denoiser")
    save(out / "decoder_state.csv", [matched])
    save(out / "decoder.csv", report.effects(root, tests))
    save(out / "decode_time.csv", tables.rates(root, ["rawfour01", "calfour01"]))
    pictures(root, out, "cal", "whole4", "synccal")


def acoustic(root, out):
    d = confirmation.load(root, "wordsdev", DEVELOPMENT)
    save(out / "delay_lips.csv", confirmation.speech(d, DEVELOPMENT))
    save(out / "delay_sync.csv", tables.alignment(root, ["syncdev2"]))
    trials = report.methods(root, "timedev")
    trials.remove("tref")
    test = [("timing", "timedev", "tref", " ".join(trials), DEVELOPMENT)]
    save(out / "delay_screen.csv", report.screening(root, test))


def body(root, out, singles):
    arms = report.methods(root, "motionmix")
    arms.remove("mplain")
    all_arms = " ".join(arms)
    tests = [
        ("versus_split", "motionmix", "mplain", all_arms, TRANSFER),
        ("versus_whole", "mixed motionmix", "full4", all_arms, TRANSFER),
    ]
    save(out / "motion.csv", report.effects(root, tests))
    save(
        out / "motion_rhythm.csv",
        report.rhythm(root, ["rhythmmix", "rhythmextra"], tests),
    )
    rows = [verify_states(root, "mixsplit:fast", "bendmix:plain")]
    for arm in singles:
        job = "single" + arm
        cfg = json.loads((root / job / "protocol.json").read_text())
        if cfg["motion"] != arm:
            raise ValueError("Mismatched single-pass readout")
        rows.append(verify_states(root, "bendmix:" + arm, job + ":fast"))
    if any(row["state"] != row["n"] or row["rgb"] != row["n"] for row in rows):
        raise ValueError("Single or control output is different from the screen")
    save(out / "motion_control.csv", rows)
    if singles:
        save(
            out / "motion_cost.csv", tables.rates(root, ["single" + a for a in singles])
        )


def endpoints(root, out, jobs):
    from .longitudinal import pair_motion
    from .posture import pairs

    expected = {
        (t, lag)
        for t, _, ends in pairs((i, i) for i in range(2, 768, 8))
        for lag in ends
    }
    traces = []
    for name in jobs:
        src = root / name
        cfg = json.loads((src / "complete.json").read_text())
        t = pd.read_csv(src / "tracks.csv")
        if len(t) != cfg["rows"] or set(t.run) != set(cfg["methods"]):
            raise ValueError("Missing endpoint tracks")
        traces.append(t)
    if not traces:
        raise ValueError("Missing endpoint comparisons")
    data = pd.concat(traces)
    result = []
    for key in TRANSFER:
        arms = {}
        for name, q in data[data.key == key].groupby("run"):
            x = q.set_index(["t", "lag"]).sort_index()
            if (
                x.index.duplicated().any()
                or set(x.index) != expected
                or (x.px.notna() != (x.points >= 6)).any()
            ):
                raise ValueError("Missing endpoint observation")
            arms[name] = x
        if set(arms) != set(data.run):
            raise ValueError("Missing test portrait")
        comparisons = [
            ("whole4", a) for a in ["rawfour01:fast", "calfour01:fast", "split2"]
        ]
        comparisons.append(("mixwhole:whole", "mixsplit:fast"))
        for name in sorted(arms):
            if name.startswith(("bendmix:", "mix2:")):
                comparisons.extend(
                    (a, name) for a in ["mixwhole:whole", "mixsplit:fast"]
                )
        result.extend(
            r for r in pair_motion(arms, comparisons) if r["label"] != "opening"
        )
    save(out / "endpoints.csv", result)


def guard_cuts(root, jobs):
    reference = None
    for job in jobs:
        folder = root / job
        cfg = json.loads((folder / "complete.json").read_text())
        rows = pd.DataFrame(tables.lines(folder / "cuts.jsonl")).sort_values(
            ["kind", "i"]
        )
        indexed = rows.set_index(["kind", "i"])
        if (
            len(rows) != cfg["samples"]
            or indexed.index.duplicated().any()
            or set(rows.kind) != {"restart", "cancel"}
            or rows.i.nunique() * 2 != len(rows)
            or set(rows.cut_step) != {1, 2, 3, 4}
            or (rows.stale == rows.suffix).any()
            or not (rows.suffix_actions > 0).any()
        ):
            raise ValueError("Missing active recovery")
        expected = indexed[
            [
                "cut_step",
                "alternate",
                "prefix",
                "state",
                "suffix",
                "stale",
                "actions",
                "suffix_actions",
            ]
        ]
        if reference is None:
            reference = expected
        elif not reference.equals(expected):
            raise ValueError("Storage changed the recovered branch")
        for row in rows.to_dict("records"):
            yield {
                "job": job,
                **{
                    k: row[k]
                    for k in [
                        "kind",
                        "i",
                        "cut_step",
                        "alternate",
                        "front",
                        "repair",
                        "cancel_ms",
                        "actions",
                        "suffix_actions",
                    ]
                },
            }


def memory(root, out, variants, repeats, repairs, cuts):
    references = []
    groups = [("prefit01", ["bank02", *variants])]
    if repeats:
        groups.append(("fullrepeat", repeats))
    for ref, methods in groups:
        for tag in methods:
            item = verify_states(root, ref + ":fast", tag + ":fast")
            references.append(item)
    save(out / "storage_proof.csv", references)
    jobs = [j for ref, names in groups for j in [ref, *names]]
    save(out / "storage.csv", tables.rates(root, jobs))
    rows = []
    for job in jobs:
        cfg, _, data = pair.read(root / job)
        if cfg["modes"] != "fast":
            raise ValueError("Expected an isolated pass")
        for v in data.values():
            rows.append(
                {
                    "job": job,
                    "key": v["portrait"],
                    "block": v["i"],
                    "first": v["front"],
                    "last": v["back"],
                    "total": v["ms"],
                }
            )
    t = pd.DataFrame(rows)
    c = t.groupby(["job", "block"]).median(numeric_only=True)
    if not np.isfinite(c.to_numpy()).all():
        raise ValueError("Invalid service")
    save(out / "storage_by_block.csv", c.reset_index())
    if repairs:
        save(out / "storage_abort.csv", tables.recoveries(root, ["repair04", *repairs]))
    if cuts:
        save(out / "guard_abort.csv", guard_cuts(root, cuts))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "panels", nargs="+", choices=("calibrate", "acoustic", "body", "memory")
    )
    ap.add_argument("--singles", nargs="+", default=[])
    ap.add_argument("--tracks", nargs="+", default=[])
    ap.add_argument("--banks", nargs="+", default=[])
    ap.add_argument("--repeats", nargs="+", default=[])
    ap.add_argument("--repairs", nargs="+", default=[])
    ap.add_argument("--cuts", nargs="+", default=[])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.tracks:
        endpoints(a.root, a.out, a.tracks)
    if "calibrate" in a.panels:
        calibrate(a.root, a.out)
    if "body" in a.panels:
        body(a.root, a.out, a.singles)
    if "acoustic" in a.panels:
        acoustic(a.root, a.out)
    if "memory" in a.panels:
        memory(a.root, a.out, a.banks, a.repeats, a.repairs, a.cuts)
