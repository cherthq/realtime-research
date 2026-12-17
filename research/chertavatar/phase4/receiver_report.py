"""Evaluate receiver reconstructions and link them to prior encoder controls."""

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.grid import subjects
from phase3.records.common import SUBJECTS, cohort, finished
from phase3.score_iqa import SHA

from .receiver import ARMS

PAIR = ["key", "shift"]
INDEX = PAIR + ["method"]


def export(root):
    info = finished(root, "receiver")
    if (
        info["weights"] != SHA
        or info["crf"] != 20
        or info["threads"] != 3
        or info["cuda"]
        or info["codec"] != finished(root, "resettest")["codec"]
    ):
        raise ValueError("Different decoder or evaluation")
    all_data = pd.DataFrame(rows(root / "receiver", "readout.jsonl", "rows"))
    trace = pd.DataFrame(rows(root / "receiver", "times.jsonl", "times"))
    score = all_data[all_data.method.ne("input")].copy()
    raw = all_data[all_data.method.eq("input")][
        INDEX
        + [
            "quality",
            "native",
            "bytes",
            "frames",
            "step",
            "wall",
            "detail",
            "motion",
            "clipped",
        ]
    ]
    ref = score.set_index(INDEX).sort_index()
    ticks = trace.sort_values(INDEX + ["i"])
    t = ticks.groupby(INDEX)
    measured = t.ms.agg(
        first="first",
        p50="median",
        p95=lambda x: x.quantile(0.95),
        late=lambda x: x.gt(1000 / 24).sum(),
        frames="size",
    )
    if not (
        np.isfinite(trace.ms).all()
        and trace.ms.gt(0).all()
        and (ticks.i == t.cumcount()).all()
        and ref.index.equals(measured.index)
        and np.allclose(ref[measured.columns], measured, rtol=1e-6)
    ):
        raise ValueError("Inconsistent single-frame traces")
    if finished(root, "fingerprint")["codec"] != info["codec"]:
        raise ValueError("Different fingerprint decoder")
    signatures = pd.DataFrame(rows(root / "fingerprint", "signature.jsonl", "rows"))
    return {
        "receiver_input": raw,
        "receiver": score,
        "receiver_frames": trace,
        "signature": signatures,
    }


def native_signatures(raw, signatures):
    """Test the first-picture selector and periodic residuals on unchanged 512 streams."""
    from .fingerprint import PERIODS
    from .lattice import choose

    modes = ["raw", "avc20", "avc30"]
    speech = signatures.key.str.contains("-")
    cohort(
        signatures[speech], key=subjects([2, 3, 4]), shift=[0, 8, 16, 24], method=modes
    )
    cohort(signatures[~speech], key=SUBJECTS, shift=[0], method=modes)
    scores = signatures.merge(raw[PAIR + ["frames"]], on=PAIR, validate="m:1")
    energies = scores[["tile" + str(n) for n in PERIODS]].to_numpy()
    observed = [choose((r.nominal, r.box), r.first) for r in scores.itertuples()]
    if not (
        len(scores) == len(signatures)
        and scores.n.eq(scores.frames).all()
        and scores.frames.gt(0).all()
        and np.isfinite(scores.select_dtypes("number")).all().all()
        and scores.q05.le(scores.q95).all()
        and (energies >= 0).all()
        and (np.diff(energies, axis=1) >= -1e-6).all()
        and (scores.tile32 <= scores.zero + 1e-6).all()
        and np.array_equal(observed, scores["select"])
    ):
        raise ValueError("Unmatched native signature or selector")
    return scores.groupby("method").agg(
        streams=("n", "size"),
        frames=("n", "sum"),
        offset=("select", "sum"),
        measured=("mean", "median"),
        calibration=("box", "median"),
        residual=("tile4", "median"),
        maximum=("first", "max"),
    )


def compare(raw, scores, times, speech, portrait):
    for t, arms in [(raw, ["input"]), (scores, ARMS)]:
        cohort(
            t[t.key.str.contains("-")],
            key=subjects([2, 3, 4]),
            shift=[0, 8, 16, 24],
            method=arms,
        )
        cohort(t[~t.key.str.contains("-")], key=SUBJECTS, shift=[0], method=arms)
        if not np.isfinite(t.select_dtypes("number")).all().all():
            raise ValueError("Invalid measurements")
    if not (
        np.isfinite(times.ms).all()
        and times.ms.gt(0).all()
        and times.method.isin(ARMS).all()
    ):
        raise ValueError("Invalid CPU time")
    count = times.groupby(INDEX).size()
    measured = scores.set_index(INDEX).sort_index()
    if not (
        count.equals(measured.frames)
        and not times.duplicated(INDEX + ["i"]).any()
        and times.i.ge(0).all()
        and (times.groupby(INDEX).i.max() + 1).equals(count)
        and (times.ms > 1000 / 24).sum() == scores.late.sum()
    ):
        raise ValueError("Missing or altered frame measurements")
    summary = []
    for panel, ref in (("speech", speech), ("portrait", portrait)):
        source = ref[(ref.width == 640) & (ref.method == "base")].set_index(PAIR)
        orig = raw.set_index(PAIR).loc[source.index]
        if not (
            orig.bytes.eq(source["size"]).all()
            and orig.frames.eq(source.frames).all()
            and np.allclose(orig.quality, source["mean"], atol=1e-3)
            and np.allclose(orig.step, source.step, atol=1e-6)
        ):
            raise ValueError("512 receiver baseline has changed")
        pivot = scores.set_index(["method"] + PAIR).sort_index()
        cubic = pivot.loc["cubic"].loc[source.index]
        for m in ARMS:
            y = pivot.loc[m].loc[source.index]
            if not (orig.bytes.eq(y.bytes).all() and orig.frames.eq(y.frames).all()):
                raise ValueError("Different transport")
            h = times[times.method.eq(m)].set_index(PAIR).loc[source.index].ms
            a = y.quality - orig.quality
            b = y.quality - cubic.quality
            row = {
                "panel": panel,
                "method": m,
                "n": len(y),
                "input_gain": a.median(),
                "input_wins": (a > 0).sum(),
                "gain": b.median(),
                "wins": (b > 0).sum(),
                "small": (y.native - orig.native).median(),
                "brightness": y.step.median() / cubic.step.median(),
                "wall": y.wall.median() / cubic.wall.median(),
                "detail": y.detail.median() / cubic.detail.median(),
                "motion": y.motion.median() / cubic.motion.median(),
                "setup": y.setup.median(),
                "median": h.median(),
                "p95": h.quantile(0.95),
                "late": int((h > 1000 / 24).sum()),
                "frames": len(h),
            }
            row["screen"] = (
                row["input_gain"] > 0
                and row["gain"] > 0
                and (panel == "speech" or min(row["input_wins"], row["wins"]) >= 6)
                and row["brightness"] <= 1.05
                and row["wall"] <= 1.05
                and row["detail"] >= 0.95
                and row["p95"] <= 10
            )
            summary.append(row)
    return pd.DataFrame(summary)


def paired_target(root):
    if finished(root, "reconstruct")["codec"] != finished(root, "receiver")["codec"]:
        raise ValueError("Codec changed")
    t = pd.DataFrame(rows(root / "reconstruct", "reconstruct.jsonl", "rows"))
    identity = t.groupby(PAIR + ["crf", "kernel"]).signature
    if (
        not identity.nunique().eq(1).all()
        or not t.signature.str.fullmatch(r"[a-f0-9]{64}").all()
    ):
        raise ValueError("Streams did not match")
    return t.drop(columns="signature").rename(columns={"kernel": "mode"})


def restoration(data, *, phase=False, confirm=False):
    from .lattice import MODES
    from .reconstruct import METHODS

    arms = MODES if phase else METHODS
    pair = ["key", "shift"]
    index = pair + ["mode", "crf"]
    score = ["psnr", "center", "structural", "detail_error", "time_error"]
    cohort(
        data,
        key=SUBJECTS if confirm else subjects(range(2, 5)),
        shift=[0] if confirm else [0, 8, 16, 24],
        mode=["bicubic", "box", "bilinear"] if confirm else ["bicubic", "box"],
        crf=[20, 30],
        method=arms,
    )
    if not (
        data.groupby(index)[["frames", "bytes"]].nunique().eq(1).all().all()
        and data[score + ["frames", "bytes"]].gt(0).all().all()
        and np.isfinite(data[score]).all().all()
        and data.structural.le(1).all()
    ):
        raise ValueError("Invalid sample or reconstruction input")
    out = []
    for (kernel, crf), d in data.groupby(["mode", "crf"]):
        q = d.set_index(["method", *pair])[score].sort_index()
        if not phase and crf == 20 and not q.loc["coded"].equals(q.loc["rate"]):
            raise ValueError("Coding calibration mismatch at fixed operating point")
        for baseline in ("pillow", "lanczos"):
            b = q.loc[baseline]
            for method in arms:
                m = q.loc[method]
                g = m - b
                s = g.median()
                p = g.psnr.groupby(g.index.get_level_values("key").str[-6:]).median()
                detail = m.detail_error.median() / b.detail_error.median()
                temporal = m.time_error.median() / b.time_error.median()
                out.append(
                    {
                        "mode": kernel,
                        "crf": crf,
                        "base": baseline,
                        "method": method,
                        "psnr": m.psnr.median(),
                        "gain": s.psnr,
                        "wins": g.psnr.gt(0).sum(),
                        "min_portrait": p.min(),
                        "center": s.center,
                        "ssim_x1000": s.structural * 1000,
                        "detail": detail,
                        "temporal": temporal,
                        "screen": p.min() > 0
                        and s.psnr > 0
                        and s.center >= 0
                        and s.structural >= 0
                        and max(detail, temporal) <= 1.02,
                    }
                )
    return pd.DataFrame(out)
