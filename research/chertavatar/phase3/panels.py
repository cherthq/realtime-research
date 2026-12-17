"""Aggregate additional screens without copying files, waveforms or transcripts."""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase1 import timing
from phase2.analyze import check_design, rows
from phase2.evidence import save_numbers

from .media_clock import correct
from .report import ID, KEYS, comparison, reopening

CASES = Path(__file__).resolve().parents[1] / "replay" / "cases.json"


def validated(root, job):
    folder = root / job
    p = json.loads((folder / "protocol.json").read_text())
    clips = rows(folder, "clips.jsonl", "clips")
    idx = {x["key"]: i for i, x in enumerate(json.loads(CASES.read_text()))}
    if "shifts" in p:
        check_design(
            folder,
            [dict(x, index=idx[x["key"]]) for x in clips],
            {"cases": "index", "shifts": "shift", "methods": "method"},
        )
    elif "repeats" in p:
        actual = [(idx[x["key"]], x["shift"], x["method"]) for x in clips]
        planned = list(
            itertools.product(p["cases"], range(0, 8 * p["repeats"], 8), p["methods"])
        )
        if sorted(actual) != sorted(planned):
            raise ValueError("Missing factorial cell")
    else:
        raise ValueError("Unknown design")
    return clips


def exact_match(root, old, new, arms):
    """Require byte comparisons to cover the same inputs, regardless of order."""
    index = {(r["key"], r["shift"], r["method"]): r for r in validated(root, old)}
    stats = []
    for row in validated(root, new):
        if row["method"] not in arms:
            continue
        old_arm = arms[row["method"]]
        control = index[row["key"], row["shift"], old_arm]
        if any(
            row[k] != control[k] for k in ["seed", "offset", "pause", "first_ticks"]
        ):
            raise ValueError("Mismatched comparison")
        full = row["noise_sha"] == control["noise_sha"]
        stats.append(
            {
                "method": row["method"],
                "same": row["digest"] == control["digest"],
                "same_duration": int(full),
                "full": full and row["full_sha"] == control["full_sha"],
            }
        )
    results = (
        pd.DataFrame(stats)
        .groupby("method")
        .agg(
            pairs=("method", "size"),
            crop_equal=("same", "sum"),
            full_comparable=("same_duration", "sum"),
            full_equal=("full", "sum"),
        )
    )
    if set(results.index) != set(arms):
        raise ValueError("Missing reference arm")
    return results.reset_index().assign(job=new)


def rapid(root, job):
    data = validated(root, job)
    f = pd.DataFrame(data)
    for field in ("noise_sha", "full_sha", "digest"):
        if not f.groupby(KEYS)[field].nunique().eq(1).all():
            raise ValueError("Different pictures or generator states")
    if any(
        g.latent_sha.tolist() != [g.latent_sha.iloc[0]] * len(g)
        for _, g in f.groupby(KEYS)
    ):
        raise ValueError("Different terminal state")
    packets = iter(rows(root / job, "packets.jsonl"))
    result = []
    for c in data:
        times = c["ms"]
        if len(times) != 10 or min(times) <= 0 or not np.isfinite(times).all():
            raise ValueError("Invalid 5-block pass")
        for i, t in enumerate(times):
            row = next(packets, None)
            if (
                row is None
                or row["tick"] != i * 16
                or row["ms"] != t
                or any(row[k] != c[k] for k in ID)
            ):
                raise ValueError("Wrong timing record")
        for front, back in zip(times[::2], times[1::2], strict=True):
            result.append(
                {
                    "method": c["method"],
                    "front": front,
                    "back": back,
                    "ms": front + back,
                }
            )
    if next(packets, None) is not None:
        raise ValueError("Extra timing")
    return (
        pd.DataFrame(result)
        .groupby("method")
        .agg(
            pairs=("ms", "size"),
            front=("front", "median"),
            back=("back", "median"),
            p50=("ms", "median"),
            p95=("ms", lambda x: x.quantile(0.95)),
        )
        .reset_index()
        .assign(job=job)
    )


def sweep(root):
    """Shared denoising. Compare decoded samples only, never standalone speed."""
    b = rows(root / "sweep-seams", "seams.jsonl", "clips")
    s = rows(root / "sweep-sc", "metrics.jsonl", "clips")
    raw = validated(root, "sweep")
    stats = []
    for c, r, d in zip(raw, s, b, strict=True):
        if (
            any(r[k] != v for k, v in c.items())
            or d["job"] != "sweep"
            or any(d[k] != c[k] for k in ID + ["digest"])
        ):
            raise ValueError("Mismatched seam film")
        keep = np.where((89 + np.arange(len(r["gaps"])) + r["offset"]) % 25 != 24)[0]
        r = correct(r)
        t = timing(r, keep)
        stats.append(
            {
                "method": r["method"],
                "stress": r["stress"],
                "flicker": d["luma_step_p95"],
                "spread": d["brightness_std"],
                "detail": d["detail"],
                "word": t["word_mae"],
                "excursion": t["excursion"],
                "opened": t["false_open"],
                "quiet": t["quiet_n"],
                "error": abs(reopening(r)["reopen_ms"]),
            }
        )
    return (
        pd.DataFrame(stats)
        .groupby(["stress", "method"])
        .agg(
            n=("method", "size"),
            luma_p95=("flicker", "median"),
            spread=("spread", "median"),
            detail=("detail", "median"),
            word=("word", "median"),
            excursion=("excursion", "median"),
            opened=("opened", "sum"),
            quiet=("quiet", "sum"),
            seen=("error", "count"),
            error=("error", "mean"),
        )
        .reset_index()
    )


def intervention(root, job, control):
    c, _, _ = comparison(root, job, control=control)
    return (
        c.groupby("method")
        .agg(
            n=("key", "size"),
            head=("head", "median"),
            shoulder=("shoulder", "median"),
            detail=("detail", "median"),
            spread=("brightness_std", "median"),
            word=("word_mae", "median"),
            excursion=("excursion", "median"),
            opened=("false_open", "sum"),
            quiet=("quiet_n", "sum"),
            seen=("reopen_ms", "count"),
            error=("reopen_ms", lambda x: x.abs().mean()),
        )
        .reset_index()
        .assign(job=job)
    )


def long_run(root, job):
    """Every sample must have a partner and all random streams must match."""
    p = json.loads((root / job / "protocol.json").read_text())
    blocks = pd.DataFrame(rows(root / job, "blocks.jsonl", "n")).rename(
        columns={"portrait": "key"}
    )
    tr = pd.DataFrame(rows(root / (job + "-sc"), "tracks.jsonl", "frames"))
    cols = ["key", "method", "i"]
    spec = [p["portraits"], p["arms"], range(p["blocks"])]
    if sorted(blocks[cols].itertuples(index=False, name=None)) != sorted(
        itertools.product(*spec)
    ) or sorted(tr[cols + ["j"]].itertuples(index=False, name=None)) != sorted(
        itertools.product(*spec, range(8))
    ):
        raise ValueError("Missing rollout samples")
    if not blocks.groupby(["key", "i"]).noise.nunique().eq(1).all():
        raise ValueError("Different seeds or divergent random consumption")
    same_latents = blocks.groupby(["key", "i"]).latent.nunique().eq(1)
    if set(p["arms"]) == {"balance", "near", "away"}:
        directions = json.loads((root / job / "anchors.json").read_text())
        probe = json.loads((root / "sinkprobe" / "bands.json").read_text())
        if (
            same_latents.all()
            or not probe["selected"]
            or directions["selected"] != probe["selected"]
            or directions["directions"] != {"balance": 0, "near": 1, "away": -1}
        ):
            raise ValueError("Missing anchor intervention")
    elif set(p["arms"]) == {"balance", "staticV", "pairV", "smoothV"}:
        if same_latents.all():
            raise ValueError("Missing value correction")
        audit = json.loads((root / job / "value.json").read_text())
        values = np.array(audit["matches"])
        if (
            values.shape != (2, 12)
            or not np.all((values > 0) & (values <= 1))
            or audit["weights"]
            != {
                "balance": [0, 0, 0],
                "staticV": [0.25, 0, 0],
                "pairV": [0, 0.25, 0],
                "smoothV": [0, 0, 0.25],
            }
        ):
            raise ValueError("Unexpected value correction gate or coverage")
    elif p["arms"] == ["balance", "repeatZ", "meanZ"]:
        check = json.loads((root / job / "prior.json").read_text())
        if (
            check != {"shared": 0.25, "width": 768}
            or same_latents.any()
            or not blocks.groupby(["key", "i"]).latent.nunique().eq(3).all()
        ):
            raise ValueError("Missing initial noise variants")
    elif p["arms"] == ["balance", "encoded", "predicted", "reverse"]:
        paired = blocks.groupby(["key", "i"])
        if not p.get("share_reference", False):
            # The optional channel has zero weights in the pinned model.
            # No effect is a negative control, never a quality improvement.
            if (
                job != "feedback"
                or not same_latents.all()
                or not paired.sha.nunique().eq(1).all()
            ):
                raise ValueError("Inactive reference control changed")
        elif job != "linked" or not paired.latent.nunique().eq(4).all():
            raise ValueError("Missing active reference intervention")
    elif p.get("use_cues") and not same_latents.all():
        raise ValueError("Appearance altered the latent trajectory")
    if not tr.silent.eq(tr.i.between(p["blocks"] // 3, p["blocks"] // 2 - 1)).all():
        raise ValueError("Incompatible silence intervals")
    tr["light"] = tr.light.abs()
    tr["face"] = tr.face_y.abs()
    tr["idle_open"] = tr.gap.gt(0.08).where(tr.silent & tr.gap.notna()).astype(float)
    tr["range"] = tr.gap.where(~tr.silent)
    summary = tr.groupby(["key", "method"]).agg(
        n=("i", "size"),
        missing=("gap", lambda x: x.isna().sum()),
        dark=("dark", lambda x: (x > 0.5).sum()),
        static_bg=("bg", "median"),
        color=("color", "median"),
        light=("light", "median"),
        light95=("light", lambda x: x.quantile(0.95)),
        face=("face", "median"),
        corr=("corr", "median"),
        detail=("detail", "median"),
        head=("head", "median"),
        shoulder=("shoulder", "median"),
        silent_open=("idle_open", "mean"),
        active_range=("range", lambda x: x.quantile(0.95) - x.quantile(0.05)),
    )
    blocks["ms"] = blocks.front + blocks.back
    values = blocks[["front", "back"]]
    if not (np.isfinite(values) & values.gt(0)).all().all():
        raise ValueError("Invalid rollout timing")
    blocks["worst"] = values.max(axis=1)
    blocks["late"] = values.gt(640).sum(axis=1)
    speed = blocks.groupby(["key", "method"]).agg(
        windows=("ms", lambda x: 2 * len(x)),
        late=("late", "sum"),
        max_ms=("worst", "max"),
        median=("ms", "median"),
        p95=("ms", lambda x: x.quantile(0.95)),
        front95=("front", lambda x: x.quantile(0.95)),
        back95=("back", lambda x: x.quantile(0.95)),
    )
    return summary.join(speed).reset_index().assign(job=job)


def reconstruction(root, job):
    """Check the known-target pairs, including the tests that got worse."""
    first, modes, variants = {
        "fitcheck": (0, [], ["fit", "other"]),
        "fitverify": (4, ["soft"], ["alternate"]),
        "fitnoise": (2, ["soft"], ["fixed0", "fixed1", "fixed4"]),
        "fittime": (6, ["soft"], ["light", "damped"]),
        "fittime2": (0, ["soft"], ["light", "damped"]),
    }[job]
    modes = ["linear", "cubic", "area", *modes]
    arms = ["cubic", "sinc", "mixed", *variants]
    if job in {"fittime", "fittime2"}:
        arms.remove("sinc")
    keys = ["key", "shift", "mode", "slot", "tick", "ticks"]
    df = pd.DataFrame(rows(root / job, "errors.jsonl", "rows"))
    expected = []
    for r in json.loads(CASES.read_text())[:2]:
        for shift in (0, 8, 16, 24):
            ticks = np.arange(round(r["pause"][1] * 25) + 27)
            valid = ticks[(89 + r["offset"] + shift + ticks) % 25 != 24]
            for j in range(first, len(valid) - 1, 8):
                for mode, i, arm in itertools.product(modes, (j, j + 1), arms):
                    expected.append(
                        (r["key"], shift, mode, i, valid[i], len(valid), arm)
                    )
    if sorted(expected) != sorted(
        df[keys + ["method"]].itertuples(index=False, name=None)
    ):
        raise ValueError("Missing or mismatched reconstruction comparison")
    if not df.motion_error.isna().eq(df.slot % 2 == 0).all():
        raise ValueError("Wrong frame pairing")
    scores = ["psnr_y", "center_psnr", "mae", "lap_error", "motion_error"]
    if not np.isfinite(df[scores].fillna({"motion_error": 0})).all().all():
        raise ValueError("Invalid reconstruction score")
    other = df.set_index(keys + ["method"])[scores]
    diff = other.subtract(other.xs("cubic", level="method"))
    diff["won"] = diff.psnr_y > 0
    diff["worse"] = diff.motion_error > 0
    return (
        diff.groupby(level=["mode", "method"])
        .agg(
            n=("psnr_y", "size"),
            better=("won", "sum"),
            motion_n=("motion_error", "count"),
            worse_motion=("worse", "sum"),
            **{k: (k, "median") for k in scores},
        )
        .reset_index()
        .assign(job=job)
    )


def tabulate(root, dest, *, speed, rolls):
    dest.mkdir(parents=True, exist_ok=True)
    save_numbers(pd.concat([rapid(root, j) for j in speed]), dest / "kernels.csv")
    save_numbers(sweep(root), dest / "duration.csv")
    save_numbers(
        pd.concat(
            [
                reconstruction(root, j)
                for j in ("fitcheck", "fitverify", "fitnoise", "fittime", "fittime2")
            ]
        ),
        dest / "reconstruction.csv",
    )
    save_numbers(
        pd.concat(
            [
                intervention(root, "focus", "neutral"),
                intervention(root, "local", "local0"),
            ]
        ),
        dest / "attention.csv",
    )
    save_numbers(pd.concat([long_run(root, j) for j in rolls]), dest / "drift.csv")
