"""Reliability of reference-relative head, iris and mouth measurements.

An estimator that changes its mind under mirroring cannot reliably detect
subtle improvements, even on paired rendered clips.
"""

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.axis_design import CONFIRM
from phase3.records.common import cohort

from .bearing_signals import VIEWS, references, samples, select


def compare(a, b):
    if a.shape != b.shape or a.ndim != 2 or not len(a):
        raise ValueError("No pairs")
    keep = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    aa, bb = a[keep], b[keep]

    def rms(x):
        return float(np.sqrt(np.mean(np.sum(x**2, axis=1))))

    if not len(aa):
        raise ValueError("No valid pairs")
    left, right = aa - aa.mean(0), bb - bb.mean(0)
    paired = (aa + bb) / 2
    centered = (left + right) / 2
    area = (aa - bb) / 2

    def norm(x):
        return np.linalg.norm(x, axis=1)

    denom = rms(left) * rms(right)
    if min(denom, rms(centered)) < 1e-12:
        raise ValueError("Flat signal")
    s = float(np.mean(np.sum(left * right, axis=1)) / denom)
    return {
        "usable": int(keep.sum()),
        "n": len(a),
        "agreement": s,
        "straight": np.median(norm(aa)),
        "mirror": np.median(norm(bb)),
        "signal": rms(centered),
        "difference": rms(area),
        "bias": float(np.linalg.norm(area.mean(0))),
        "scatter": rms((left - right) / 2),
        "median": np.median(norm(paired)),
        "p95": np.quantile(norm(paired), 0.95),
        "change95": np.quantile(abs(norm(aa) - norm(bb)), 0.95),
    }


def export(root):
    data = []
    for job, (who, _) in CONFIRM.items():
        (a, b), _, _ = samples(root, job)
        old = pd.DataFrame(rows(root / (job + "-sc"), "tracks.jsonl", "frames"))
        old = old[(old.method == "balance") & (old.key == who)].sort_values(["i", "j"])
        if len(old) != 1920 or not np.array_equal(old.i * 8 + old.j, np.arange(1920)):
            raise ValueError("Unmatched sampling")
        for name, c in (
            ("iris_offset", slice(0, 2)),
            ("bearing", slice(2, 4)),
            ("gap", slice(4, 5)),
            ("aperture", slice(5, 6)),
        ):
            if not np.allclose(
                old[name], np.linalg.norm(a[:, c], axis=1), atol=1e-5, equal_nan=True
            ):
                raise ValueError(f"Different straight reading on {job} {name}")
            silence = old.silent.to_numpy(bool)
            for label, ix in (("all", np.ones_like(silence)), ("quiet", silence)):
                data.append(
                    {
                        "job": job,
                        "key": who,
                        "mode": name,
                        "panel": label,
                        **compare(a[ix, c], b[ix, c]),
                    }
                )
    return {"bearing": pd.DataFrame(data)}


def check(data):
    cohort(
        data,
        job=list(CONFIRM),
        mode=["iris_offset", "bearing", "gap", "aperture"],
        panel=["all", "quiet"],
    )
    if not (
        data.key.eq(data.job.map({k: v[0] for k, v in CONFIRM.items()})).all()
        and np.isfinite(data.select_dtypes("number")).all().all()
        and data.n.eq(data.panel.map({"all": 1920, "quiet": 320})).all()
        and data.usable.between(1, data.n).all()
        and data.signal.gt(0).all()
        and data.agreement.abs().le(1.000001).all()
        and data.p95.ge(data["median"]).all()
        and np.allclose(data.difference**2, data.scatter**2 + data.bias**2, atol=1.0e-6)
    ):
        raise ValueError("Inconsistent measurement report")
    group = data.assign(
        scatter_ratio=data.scatter / data.signal, usable_fraction=data.usable / data.n
    ).groupby(["panel", "mode"])
    return group[
        ["agreement", "scatter_ratio", "change95", "median", "p95", "usable_fraction"]
    ].median()


def inspect(root):
    results = []
    for job, (who, _) in CONFIRM.items():
        (a, b), last, _ = samples(root, job)
        refs = references(root, job)
        if any(refs[-1][k] != last[k] for k in VIEWS):
            raise ValueError("Unreliable repeated landmark extraction")
        for method in ("photo", "single", "median"):
            q = select(refs, method)
            for key, c in (("eyes", slice(0, 2)), ("turn", slice(2, 4))):
                shifts = [np.subtract(last[k][key], q[k][key]) for k in VIEWS]
                if key == "eyes" and any(q[k]["lid"] < 0.12 for k in VIEWS):
                    raise ValueError("Opening selected closed eyes")
                z = compare(a[:, c] + shifts[0], b[:, c] + shifts[1])
                results.append(
                    {"job": job, "key": who, "method": method, "mode": key, **z}
                )
    return {"openings": pd.DataFrame(results)}


def reference_check(tab):
    cohort(
        tab,
        job=list(CONFIRM),
        method=["photo", "single", "median"],
        mode=["eyes", "turn"],
    )
    fixed = tab.groupby(["job", "mode"])[
        ["usable", "n", "signal", "agreement", "scatter"]
    ]
    if not (
        (fixed.max() - fixed.min()).abs().lt(1e-5).all().all()
        and tab.n.eq(1920).all()
        and tab.usable.between(1, 1920).all()
        and np.allclose(tab.difference**2, tab.scatter**2 + tab.bias**2, atol=1e-6)
    ):
        raise ValueError("Changing reference altered the trajectories")
    return tab.groupby(["mode", "method"])[
        ["bias", "scatter", "change95", "p95"]
    ].median()
