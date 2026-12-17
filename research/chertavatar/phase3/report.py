"""Paired, data-free reporting for the checkpoint and decoder experiment."""

import argparse
import itertools
import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from phase1 import movement
from phase2.analyze import rows, window_trials
from phase2.evidence import save_numbers

from .media_clock import correct

KEYS = ["key", "shift"]
ID = [*KEYS, "method"]
MEASURES = [
    "jump",
    "visible",
    "flash",
    "face",
    "bg",
    "turn",
    "next",
    "next_acc",
    "area",
    "max9",
    "inside",
    "edge",
]
CONTROL = "checkpoint"
HERE = Path(__file__).resolve().parents[1] / "evidence" / "phase3"


def stride(m, *, window=16):
    if window not in (8, 16):
        raise ValueError("Expected quarters or halves")
    return 32 if m in ("native", "adaptive") else window


def reopening(r):
    """Secondary measure. Look for closure in the whole pause, then reopening.

    An always-open or undetected face has no observed crossing. Neither
    observation receives a zero error. All ticks are on the 24 fps mask.
    """
    a, b = np.rint(np.asarray(r["pause"]) * 25).astype(int)
    ticks = np.arange(a, b + 13)
    ticks = ticks[(89 + r["offset"] + ticks) % 25 != 24]

    def onset(values):
        v = np.asarray(values, dtype=float)[ticks]
        if not np.isfinite(v).all():
            return np.nan
        closed = (v[:-1] <= 0.08) & (v[1:] <= 0.08) & (ticks[1:] < b)
        starts = np.flatnonzero(closed)
        if len(starts):
            hits = ticks[(v > 0.08) & (ticks > ticks[starts[0] + 1])]
            if len(hits):
                return hits[0]
        return np.nan

    g, ref = onset(r["gaps"]), onset(r["reference"])
    return {
        "reopen_ms": 40 * (g - ref),
        "reopen_seen": int(np.isfinite(g)),
        "reference_seen": int(np.isfinite(ref)),
    }


def comparison(root, job, *, control=CONTROL, seams=None, window=16, looks=None):
    length = partial(stride, window=window)
    clips, packets = window_trials(
        root, [job], stride=length, reference=control, align=correct
    )
    scored = rows(root / (job + "-sc"), "metrics.jsonl", "clips")
    bounds = rows(root / (seams or job + "-seams"), "seams.jsonl", "clips")
    anchors = {(r["key"], r["shift"]): r for r in scored if r["method"] == control}
    if len(bounds) != len(scored):
        raise ValueError("Missing boundary score")
    covers = {}
    visual = []
    for r, a in zip(scored, bounds, strict=True):
        if a["job"] != job or any(a[k] != r[k] for k in ID + ["digest", "stress"]):
            raise ValueError("Unmatched boundary score")
        pair = r["key"], r["shift"]
        base = anchors[pair]
        if any(
            r[k] != base[k]
            for k in (
                "seed",
                "portrait",
                "offset",
                "cut",
                "pause",
                "stress",
                "reference",
            )
        ):
            raise ValueError("Unmatched recording or history")
        expected_look = 7 if looks is None else looks[r["method"]]
        if r["first_ticks"] != length(r["method"]) + expected_look:
            raise ValueError("Lookahead changed")
        covers.setdefault(pair, set()).add(len(r["ms"]) * length(r["method"]))
        if (len(r["ms"]) * length(r["method"])) % 32:
            raise ValueError("Incomplete block")
        df = movement(r)
        visual.append(
            dict(
                **{k: r[k] for k in ID},
                same_state=r["latent_sha"] == base["latent_sha"],
                same_rng=r["noise_sha"] == base["noise_sha"],
                same_crop=r["digest"] == base["digest"],
                peak_gib=r["peak"] / 2**30,
                iris=df.iris.median(),
                **reopening(correct(r)),
                eye=df.eye.median(),
                **{
                    k: v
                    for k, v in a.items()
                    if k not in ID + ["digest", "stress", "boundaries", "job"]
                },
            )
        )
    if any(len(v) != 1 for v in covers.values()):
        raise ValueError("Unmatched duration")
    clips = clips.merge(pd.DataFrame(visual), on=ID, validate="one_to_one")
    boundaries = []
    for r, a in zip(scored, bounds, strict=True):
        expected = [
            t for t in range(3, len(r["gaps"]) - 9) if (t + r["offset"]) % window == 0
        ]
        if expected != [s["t"] for s in a["boundaries"]]:
            raise ValueError("Boundary coverage mismatch")
        for s in a["boundaries"]:
            pos = (s["t"] + r["offset"]) % 32
            kind = "quarter" if pos % 16 else "mid" if pos else "block"
            if s["type"] != kind or any(not np.isfinite(s[k]) for k in MEASURES):
                raise ValueError("Invalid boundary")
            boundaries.append(
                dict(
                    **{k: r[k] for k in ID},
                    mode=kind,
                    t=s["t"],
                    **{k: s[k] for k in MEASURES},
                )
            )
    return clips, packets, pd.DataFrame(boundaries)


def timings(clips, packets, *, window=16):
    length = partial(stride, window=window)
    lengths = packets.groupby(ID).size()
    if (
        not lengths.index.sort_values().equals(clips.set_index(ID).index.sort_values())
        or clips.duplicated(ID).any()
        or clips.empty
        or clips.groupby(KEYS).size().min() != clips.method.nunique()
        or not (packets.groupby(ID).cumcount() * packets.method.map(length))
        .eq(packets.tick)
        .all()
        or not (np.isfinite(packets.ms) & packets.ms.gt(0)).all()
    ):
        raise ValueError("Unpaired clips or interrupted render")
    lengths = lengths * lengths.index.get_level_values("method").map(length)
    if (lengths % 32).any() or (lengths.groupby(level=KEYS).nunique() != 1).any():
        raise ValueError("Unmatched or incomplete blocks")
    pairs = packets.groupby([*ID, packets.tick // 32]).ms.sum()
    table = []
    for arm, g in packets.groupby("method"):
        block = pairs.xs(arm, level="method")
        ticks = length(arm)
        front = g[g.tick % 32 == 0].ms
        back = g[g.tick % 32 != 0].ms
        table.append(
            {
                "method": arm,
                "blocks": len(block),
                "p50": block.median(),
                "p95": block.quantile(0.95),
                "front50": front.median(),
                "front95": front.quantile(0.95),
                "back50": back.median(),
                "back95": back.quantile(0.95),
                "late": int((g.ms > ticks * 40).sum()),
                "max_ms": g.ms.max(),
                "peak_gib": clips.loc[clips.method == arm, "peak_gib"].max(),
            }
        )
    return pd.DataFrame(table).set_index("method")


def labels(frame):
    # 0/16 on the first recording were used for development. 8/24 change
    # timing only. The remaining three recordings have source warnings.
    return np.where(
        frame.stress, "stress", np.where(frame["shift"].isin([0, 16]), "dev", "offset")
    )


def sensitivity(packets, bounds, control=CONTROL):
    """Remove one recording or one portrait at a time, keeping pairs intact.

    Repeated offsets do not create new recordings. This is a sensitivity
    analysis on fixed material and does not estimate population uncertainty.
    """
    costs = (
        packets.groupby([*KEYS, "method", packets.tick // 32])
        .ms.sum()
        .unstack("method")
    )
    b = bounds.loc[bounds["mode"] == "block"]
    jumps = b.pivot(index=[*KEYS, "t"], columns="method", values="max9")
    if (
        costs.isna().to_numpy().any()
        or jumps.isna().to_numpy().any()
        or not costs.columns.equals(jumps.columns)
    ):
        raise ValueError("Unpaired sensitivity panel")
    names = {part for case in packets.key.unique() for part in case.rsplit("-", 1)}
    trials = []
    for split in sorted(names | {"all"}):

        def subset(d, split=split):
            subjects = d.index.get_level_values("key")
            remove = [split in name.rsplit("-", 1) for name in subjects]
            return d[~np.asarray(remove)]

        price = subset(costs)
        peak = subset(jumps)
        if price.empty or peak.empty:
            continue
        p95 = price.quantile(0.95)
        for method in price:
            trials.append(
                {
                    "panel": split,
                    "method": method,
                    "blocks": len(price),
                    "over_native": 100 * (p95[method] / p95["native"] - 1),
                    "saved_pct": 100 * (1 - p95[method] / p95[control]),
                    "joins": len(peak),
                    "lower": (peak[method] < peak[control]).sum(),
                    "peak_delta": (peak[method] - peak[control]).median(),
                }
            )
    return pd.DataFrame(trials)


def summary(clips, packets, bounds, *, control=CONTROL):
    time = timings(clips, packets)
    fields = [
        "head",
        "shoulder",
        "iris",
        "eye",
        "detail",
        "brightness_std",
        "velocity",
        "acceleration",
        "luma_step_p95",
        "excursion",
        "word_mae",
        "pause_mae",
    ]
    clips = clips.assign(panel=labels(clips))
    overview = clips.groupby(["panel", "method"])[fields].median()
    rows = []
    for panel, p in clips.groupby("panel"):
        # A crossing at the left edge is censored. Use the same paired subset
        # for everyone and retain the exclusions and misses as outcomes.
        valid = p.edge.eq(0) & p.ref_edge.eq(0) & p["miss"].eq(0) & p.absolute.notna()
        common = valid.groupby([p[k] for k in KEYS]).transform("all")
        later = p.reopen_ms.notna().groupby([p[k] for k in KEYS]).transform("all")
        for name, g in p.groupby("method"):
            common_arm = g.loc[common.loc[g.index]]
            observed = g.loc[later.loc[g.index], "reopen_ms"]
            rows.append(
                {
                    "panel": panel,
                    "method": name,
                    "cases": len(g),
                    "common": len(common_arm),
                    "edge": g.edge.sum(),
                    "miss": g["miss"].sum(),
                    "mae": common_arm.absolute.mean(),
                    "signed": common_arm.signed.median(),
                    "reopen": len(observed),
                    "reopen_med": observed.abs().median() if len(observed) else np.nan,
                    "reopen_mean": observed.abs().mean(),
                    "open_during": g.reopen_seen.sum(),
                    "open": g.false_open.sum(),
                    "quiet": g.quiet_n.sum(),
                    "miss_active": g.missed_active.sum(),
                    "same_state": g.same_state.sum(),
                    "same_rgb": g.same_rgb.sum(),
                    "same_crop": g.same_crop.sum(),
                    "missing": g.missing.sum(),
                }
            )
    sync = pd.DataFrame(rows).set_index(["panel", "method"])
    b = bounds.merge(clips[ID + ["panel"]], on=ID, validate="many_to_one")
    if (
        len(b) != len(bounds)
        or b.duplicated(ID + ["t"]).any()
        or (b.groupby(KEYS + ["mode", "t"]).size() != len(time)).any()
    ):
        raise ValueError("Unmatched boundaries")
    ref = b[b.method == control].set_index(KEYS + ["mode", "t"])["max9"]
    b["lower_peak"] = (
        b.max9.to_numpy() < ref.loc[b.set_index(KEYS + ["mode", "t"]).index].to_numpy()
    )
    joints = b.groupby(["panel", "mode", "method"])
    seams = (
        joints[MEASURES]
        .median()
        .assign(n=joints.size(), lower_peak=joints.lower_peak.sum())
    )
    results = {"render": time, "motion": overview, "opening": sync, "seams": seams}
    if "native" in time.index:
        results["sensitivity"] = sensitivity(packets, bounds, control)
    return results


def export(root, job, dest, *, control=CONTROL, seams=None):
    if job == "repeat":
        cases = json.loads((HERE.parents[1] / "replay" / "cases.json").read_text())
        planned = {d["key"]: d["seed"] + 30001 for d in cases}
        if any(
            r["seed"] != planned[r["key"]]
            for r in rows(root / job, "clips.jsonl", "clips")
        ):
            raise ValueError("Wrong seed in repeat trial")
    data = comparison(root, job, control=control, seams=seams)
    dest.mkdir(parents=True, exist_ok=True)
    for name, df in zip(("clips", "packets", "seams"), data, strict=True):
        save_numbers(df, dest / (name + ".csv"))
    protocol = json.loads((root / job / "protocol.json").read_text())
    fields = (
        "cases",
        "methods",
        "shifts",
        "seed",
        "seed_offset",
        "width",
        "height",
        "period_ms",
        "rest_ms",
        "fused_rms",
        "rotate",
        "freeze_text",
        "normalized_text",
        "shared",
        "group_rows",
        "cue_cache",
        "affine",
        "workspace",
        "pixels",
        "swap_cues",
        "prepared_audio",
        "reuse_history",
    )
    manifest = {k: protocol[k] for k in fields if k in protocol}
    manifest["control"] = control
    (dest / "design.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf8"
    )


def coverage(design, cases, clips, packets, seams):
    """Detect even a missing whole block or join across every arm."""
    for k in ("cases", "shifts", "methods"):
        if not design[k] or len(design[k]) != len(set(design[k])):
            raise ValueError("Invalid design")
    expected, costs, boundaries = [], [], []
    for index, lag, method in itertools.product(
        design["cases"], design["shifts"], design["methods"]
    ):
        if not 0 <= index < len(cases) or not 0 <= lag < 32:
            raise ValueError("Invalid panel index")
        row = cases[index]
        stress = bool(row["warnings"])
        offset = row["offset"] + lag
        n = round(row["pause"][1] * 25) + 27
        # The original zero-offset screened clips include a longer tail.
        end = 224 if not lag and not stress else ((offset + n + 31) // 32) * 32
        key = (row["key"], lag, method)
        expected.append((*key, stress, (stride(method) + 7) * 40))
        costs.extend((*key, stress, t) for t in range(0, end, stride(method)))
        for t in range(3, n - 9):
            if (offset + t) % 16 == 0:
                boundaries.append((*key, "mid" if (offset + t) % 32 else "block", t))
    for table, additional, target in (
        (clips, ["stress", "look_ms"], expected),
        (packets, ["stress", "tick"], costs),
        (seams, ["mode", "t"], boundaries),
    ):
        if sorted(table[ID + additional].itertuples(index=False, name=None)) != sorted(
            target
        ):
            raise ValueError("Incomplete comparison or invalid time grid")
    if not np.isfinite(seams[MEASURES]).to_numpy().all():
        raise ValueError("Invalid boundary metric")


def exactness(clips):
    """Keep a changed or missing control from looking like a speed improvement."""
    if not clips.same_rng.eq(True).all():
        raise ValueError("Unmatched random consumption")
    base = clips[clips.method.isin(["checkpoint", "exact"])]
    if not base[["same_crop", "same_rgb", "same_state"]].eq(True).all().all():
        raise ValueError("Reference path no longer exactly matches the checkpoint")
    if not clips.loc[clips.method.ne("native"), "same_state"].eq(True).all():
        raise ValueError("Decoder changed the terminal state")


def read(root):
    design = json.loads((root / "design.json").read_text())
    data = [pd.read_csv(root / (f + ".csv")) for f in ("clips", "packets", "seams")]
    cases = json.loads((HERE.parents[1] / "replay" / "cases.json").read_text())
    coverage(design, cases, *data)
    if design["control"] in (CONTROL, "exact") and "exact" in design["methods"]:
        exactness(data[0])
    return summary(*data, control=design["control"])


def replication(root):
    """Audit the fresh-seed comparison separately from the original sweep."""
    design = json.loads((root / "design.json").read_text())
    fixed = {
        "seed": 23831,
        "seed_offset": 30001,
        "width": 512,
        "height": 384,
        "cases": list(range(8)),
        "shifts": [0, 8, 16, 24],
        "methods": ["native", "checkpoint", "exact", "balance", "joint"],
        "control": CONTROL,
        "period_ms": 1280,
        "rest_ms": 425,
        "freeze_text": True,
        "normalized_text": True,
        "shared": True,
        "group_rows": True,
        "affine": True,
        "workspace": True,
        "pixels": True,
        "rotate": True,
        "fused_rms": True,
        "cue_cache": False,
        "prepared_audio": None,
        "reuse_history": None,
    }
    if any(
        name not in design or design[name] != value for name, value in fixed.items()
    ):
        raise ValueError("Wrong replication panel or settings")
    return read(root)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--private", type=Path)
    cli.add_argument("--job", default="final")
    cli.add_argument("--control", default=CONTROL)
    cli.add_argument("--dest", type=Path, default=HERE)
    args = cli.parse_args()
    if args.private:
        export(args.private, args.job, args.dest, control=args.control)
    for name, df in read(args.dest).items():
        print(name)
        print(df.round(3).to_string())
