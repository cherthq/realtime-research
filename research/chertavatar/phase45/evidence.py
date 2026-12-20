"""Audit aggregate evidence without videos, transcripts, credentials or an H100.

The speed table can be recomputed with the matched per-block times and equality
flags. Flags are assertions by the instrumented renderer, not original pixels.
Checking numbers is not an independent model or human evaluation.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import intervals, tables

HERE = Path(__file__).resolve().parents[1] / "evidence" / "phase45"
TIMES = ("ms", "front", "back")
HASHES = ("rgb", "cue", "latent", "state")
SPEED = [
    "job",
    "key",
    "i",
    "steps",
    "seed",
    "control",
    "trial",
    *HASHES,
    *(f"{a}_{k}" for a in ("a", "b") for k in TIMES),
]


def need(cond, msg):
    if not cond:
        raise ValueError(msg)


def create(root, source, groups):
    out = []
    for group in groups:
        frame = pd.read_csv(root / f"{group}.csv")
        _, events = tables.paired(source, list(frame.job))
        out.append(events[SPEED].assign(cohort=group))
    data = pd.concat(out, ignore_index=True)
    data.to_csv(
        root / "timings.csv", index=False, lineterminator="\n", float_format="%.4f"
    )


def verify_speed(data, summary):
    need(
        not data.empty and not data.duplicated(["job", "key", "i"]).any(),
        "Duplicate pair or no data",
    )
    need(
        set(data.job) == set(summary.job) and summary.job.is_unique,
        "Incomplete pairing",
    )
    need(data.steps.eq(4).all(), "Step count changed")
    need(
        set(zip(data.control, data.trial)) <= {("native", "whole"), ("split", "fast")},
        "Mixed renderers",
    )
    need(all(data[k].isin([0, 1]).all() for k in HASHES), "Invalid equality bit")
    for side in ("a", "b"):
        for k in TIMES:
            need(np.isfinite(data[f"{side}_{k}"]).all(), "Nonfinite time")
        split = data[data.control.eq("split")]
        rem = split[f"{side}_ms"] - split[f"{side}_front"] - split[f"{side}_back"]
        need(rem.abs().le(0.00021).all(), "Inconsistent packet durations")
    exact = pd.DataFrame(intervals.exact(data.to_dict("records"))).set_index("job")
    want = summary.set_index("job")
    need(set(exact.columns) == set(want.columns), "Changed evaluation schema")
    for name in want.columns:
        x = exact.loc[want.index, name]
        y = want[name]
        if name in ("control", "trial"):
            need(x.eq(y).all(), "Changed policy")
        else:
            np.testing.assert_allclose(
                pd.to_numeric(x).astype(float),
                y.astype(float),
                equal_nan=True,
                rtol=8e-7,
                atol=1e-7,
                err_msg=f"Mismatch in {name}",
            )
    return len(data)


def speed(root):
    d = pd.read_csv(root / "timings.csv")
    n = 0
    need(set(d.cohort) >= {"paired", "retest"}, "Missing matched cohorts")
    for label, group in d.groupby("cohort"):
        need(label in {"paired", "retest", "rescheck"}, "Unexpected cohort")
        n += verify_speed(group, pd.read_csv(root / f"{label}.csv"))
    need(
        n == len(d) and not d.duplicated(["job", "key", "i"]).any(),
        "Repeated speed pair across cohorts",
    )
    print(
        f"Rebuilt service distributions, intervals and hash counts for {n} matched blocks"
    )


def ledger(root):
    frame = pd.read_csv(root / "results.tsv", sep="\t", keep_default_na=False)
    need(
        frame.job.is_unique and frame.job.str.fullmatch("[a-z0-9_-]+").all(),
        "Invalid job",
    )
    need(frame.revision.str.fullmatch("[0-9a-f]{7,40}").all(), "Missing revision")
    need(frame.kind.isin(["cpu", "torch", "gpu", "iqa"]).all(), "Invalid executor")
    need(frame.task.str.fullmatch("[a-z_0-9]+").all(), "Invalid experiment name")
    need(
        frame.status.isin(["complete", "thermal", "failed", "timeout", "oom"]).all(),
        "Open or unknown job",
    )
    for row in frame.itertuples():
        need((row.status == "complete") == (int(row.exit) == 0), "Exit code mismatch")
        need(isinstance(json.loads(row.values), dict), "Expected numeric metadata")
        need(
            not re.search(
                r"(?:^|\s)(?:/|~|[a-zA-Z]:)|@|://|(?:token|password|api.key)\s",
                row.arguments,
            ),
            "Do not release private path or credential parameters",
        )
    history = pd.read_csv(root / "sources.csv", dtype=str)
    need(frame.job.equals(history.job), "Missing source audit")
    need((history.module == frame.task + ".py").all(), "Wrong code entry point")
    need(history.revision.str.fullmatch("[0-9a-f]{40}").all(), "Noncanonical revision")
    need((history.revision.str[:7] == frame.revision).all(), "Revision mismatch")
    for col in ["source_sha256", "tree_sha256"]:
        need(history[col].str.fullmatch("[0-9a-f]{64}").all(), "Malformed file digest")
    need(
        (history.groupby("revision").tree_sha256.nunique() == 1).all(),
        "Two trees assigned to a revision",
    )
    need(
        (history.groupby(["revision", "module"]).source_sha256.nunique() == 1).all(),
        "Two files assigned to same name",
    )
    print("Observed runs", frame.status.value_counts().to_dict())
    return set(frame[frame.status == "complete"].job)


def core(root):
    def get(k):
        return pd.read_csv(root / f"{k}.csv")

    for name in ("paired", "retest", "crosscheck", "storage_proof"):
        z = get(name)
        for field in ("rgb", "state"):
            need(z.n.eq(z[field]).all(), f"{name} failed equality")
    base = get("paired").set_index("job").loc["whole02"]
    need((base.n, base.portraits) == (120, 10), "Discovery coverage")
    m = get("retest").set_index("job")
    for r in ["mixwhole", "mixsplit"]:
        need((m.loc[r].n, m.loc[r].portraits) == (192, 8), "Transfer coverage")
    decoder = get("decoder_state")
    need(decoder.n.eq(decoder.state).all(), "Readout changed state")
    work = get("arithmetic")
    np.testing.assert_allclose(
        work.current_only_ops * 1e3 / work.peak_assumption,
        work.optimistic_ms,
        rtol=1e-6,
    )
    quick = get("rank")
    need(
        quick.arm.is_unique and quick.iloc[0].eligible and quick.iloc[0].arm == "weak",
        "Exposure selection changed",
    )
    move = get("transfer")
    need(move.n.eq(8).all() and move.paired.notna().all(), "Missing portrait contrasts")
    for name in ["duration", "recover"]:
        f = get(name)
        need(
            f.dark_ticks.ge(f.black_ticks).all() and f.black_ticks.ge(0).all(),
            "Impossible dark count",
        )


def replay(root):
    clock = pd.read_csv(root / "pcm.csv").set_index("job")
    arms = ["plain", "flow0", "fixed0", "burst0", "stall0"]
    need(
        set(clock.index) == {"mixctx" + a for a in arms} and clock.index.is_unique,
        "One acoustic policy is missing",
    )
    need(
        clock.n.eq(192).all() and clock.loc["mixctxplain", "equal_blocks"] == 192,
        "Control replay failed",
    )
    need(
        clock.front_late.eq(0).all() and clock.back_late.eq(0).all(),
        "Late context screen",
    )
    need(clock[["front_seen", "back_seen"]].le(7).all().all(), "Unbounded lookahead")
    motion = pd.read_csv(root / "confirm.csv")
    need(
        motion.panel.nunique() == 5
        and motion.trial.nunique() == 9
        and motion.n.eq(8).all(),
        "Missing quality comparison",
    )
    match = pd.read_csv(root / "lips_paired.csv")
    need(
        set(match.trial) == set(motion.trial) and match.n.eq(8).all(),
        "Missing lip study",
    )
    need(
        match.groupby(["trial", "metric"]).mirror.nunique().eq(2).all(),
        "Missing flipped control",
    )
    for group in ["sync", "delay_sync"]:
        s = pd.read_csv(root / (group + ".csv"))
        need(s.groupby("arm").section.nunique().eq(5).all(), "Missing timing section")
        need((s["within_40"] <= s.offsets).all(), "Inconsistent shifted control")
    data = pd.read_csv(root / "delivery_repeat.csv")
    need(len(data) == 54 and data.n.sum() == 4608, "Incomplete transport simulation")
    need(
        not data.duplicated(["job", "mode", "transit", "stress"]).any(),
        "Duplicate condition",
    )
    flow = data[data.job.eq("mixctxflow0") & data["mode"].eq("bound80")]
    need(
        flow.n.sum() == 512
        and flow["gaps"].sum() == 0
        and flow["over_160_ms"].sum() == 0,
        "Simulated delivery claim failed",
    )
    need(flow[flow.stress.eq("normal")].n.sum() == 96, "Wrong normal count")
    full = pd.read_csv(root / "cut_clock.csv")
    need(np.isfinite(full.idle_ms).all(), "Missing cut observation")
    need(
        np.allclose(full.old_video_ms + full.held_ms, full.idle_ms, atol=0.002),
        "Muted duration mismatch",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", nargs="?", type=Path, default=HERE)
    p.add_argument(
        "--input", type=Path, help="Rebuild timing rows from private job folders"
    )
    p.add_argument(
        "--partial",
        action="store_true",
        help="Only run the initial timing and control audit",
    )
    args = p.parse_args()
    if args.input:
        create(args.root, args.input, ["paired", "retest"])
    speed(args.root)
    core(args.root)
    if not args.partial:
        from .checks import audit
        from . import extended_checks, replication_checks, service_checks

        replay(args.root)
        audit(args.root)
        extended_checks.audit(args.root)
        service_checks.audit(args.root)
        replication_checks.audit(args.root)
        completed = ledger(args.root)
        need(
            set(pd.read_csv(args.root / "timings.csv").job) <= completed,
            "Incomplete experiment claimed in timing data",
        )


if __name__ == "__main__":
    main()
