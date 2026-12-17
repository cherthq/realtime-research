"""Reconstruct paired VM receiver results. All splits use recorded input.

Each phase is a repeated measurement of the same conversation. Uncertainty
is sensitivity to where the response arrived within a 32-tick cycle only.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import playback
from .intervals import bootstrap
from .tables import save

COSTS = ["voice_ms", "context_slot_ms", "compute_ms", "delivery_ms", "play_ms"]


def paired(t, name, ref="base7"):
    if t.duplicated(["mode", "name", "phase"]).any():
        raise ValueError("Duplicated turn")
    for trace, group in t.groupby("name"):
        if group.cut_ms.notna().any():
            raise ValueError("Separate interrupted turns from full replies")
        base = group[group["mode"] == ref].set_index("phase").sort_index()
        for arm, part in group.groupby("mode"):
            if arm == ref:
                continue
            trial = part.set_index("phase").sort_index()
            if (
                not base.index.equals(trial.index)
                or not base.input_sha.equals(trial.input_sha)
                or not base.marker_ms.equals(trial.marker_ms)
            ):
                raise ValueError("Different inputs or phases")
            diff = trial[COSTS + ["delay_ms"]] - base[COSTS + ["delay_ms"]]
            np.testing.assert_allclose(
                diff[COSTS].sum(axis=1), diff.delay_ms, atol=0.011
            )
            if trace == "math":
                for col in ["annotated_lo", "annotated_hi"]:
                    np.testing.assert_allclose(
                        trial[col] - base[col], diff.delay_ms, atol=0.011
                    )
            if len(diff) > 1:
                estimate, low, high = bootstrap(diff.to_numpy())
            else:  # The single-phase receiver smoke test.
                estimate, low, high = diff.to_numpy()[0], [None], [None]
            yield {
                "job": name,
                "trace": trace,
                "arm": arm,
                "reference": ref,
                "phases": len(diff),
                "faster": (diff.delay_ms < -0.1).sum(),
                "slower": (diff.delay_ms > 0.1).sum(),
                "median_delta": estimate[-1],
                "low": low[-1],
                "high": high[-1],
                "mean_delta": diff.delay_ms.mean(),
                **{key: diff[key].mean() for key in COSTS},
                "worst_delta": diff.delay_ms.max(),
                "new_speech_gaps": (
                    (base.inserted_ms < 0.01) & (trial.inserted_ms > 0.01)
                ).sum(),
                "new_display_gaps": (
                    (base.gaps_ms < 0.01) & (trial.gaps_ms > 0.01)
                ).sum(),
            }


def alignment(root, name, t):
    src = root / name
    doc = json.loads((src / "complete.json").read_text())
    if doc["source"] != t.attrs["job"]:
        raise ValueError("Mismatched sync source")
    measured = pd.read_csv(src / "alignment.csv")
    keys = ["name", "mode", "phase"]
    observed = measured[keys].drop_duplicates()
    if len(observed) != len(t) or len(
        t.merge(observed, on=keys, validate="one_to_one")
    ) != len(t):
        raise ValueError("Mismatched phase set")
    return list(playback.sync(src, len(t)))


def write(root, output, full, cuts):
    output.mkdir(parents=True, exist_ok=True)
    plays, rel, heard, reads = [], [], [], []
    for case in full:
        name, sync = case.split(":")
        src = root / name
        t = playback.load(src)
        t.attrs["job"] = name
        plays.extend(playback.aggregate(src))
        rel.extend(paired(t, name))
        heard.extend(alignment(root, sync, t))
        if set(t["mode"]) & {"flow0", "free0"}:
            reads.extend(playback.refresh(src))
    save(output / "playout.csv", plays)
    save(output / "delay.csv", rel)
    save(output / "decoded.csv", heard)
    if reads:
        save(output / "received.csv", reads)
    if cuts:
        rows = [row for job in cuts for row in playback.aggregate(root / job)]
        if any("max_stale_ms" not in r for r in rows):
            raise ValueError("Missing cut measurements")
        save(output / "muted.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--full", nargs="+", required=True, help="playback:alignment")
    parser.add_argument("--cuts", nargs="+")
    args = parser.parse_args()
    write(args.root, args.output, args.full, args.cuts)
