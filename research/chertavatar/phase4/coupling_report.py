"""Within-tick motion agreement, cross-grid noise projection and intervention costs."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows, window_trials
from phase3.media_clock import correct
from phase3.records.common import cohort, finished, pairing

from . import combined_report as layout
from . import cosine, grid

KEYS = list(layout.MARKS)
PAIR = cosine.PAIR
WIDTHS = (640, 768)


def flow(r):
    """Head and mean shoulder motion net of background. Keep the display cadence."""
    values = []
    last = None
    for t, _, _, region in r["motion"]:
        if last is not None:
            left, right, head, bg = np.array(
                [(np.nan, np.nan) if v is None else v for v in region]
            )
            if t - last not in (1, 2):
                raise ValueError("Invalid motion interval")
            means = np.stack([head, (left + right) * 0.5])
            values.append((t, (means - bg) / (t - last)))
        last = t
    return pd.Series(dict(values))


def errors(records, arms=PAIR):
    if set(records) != {"base", *arms}:
        raise ValueError("Require all matched fields")
    seq = {k: flow(r) for k, r in records.items()}
    if not all(t.index.equals(seq["base"].index) for t in seq.values()):
        raise ValueError("Comparison on different display ticks")
    v = {k: np.stack(t) for k, t in seq.items()}
    common = np.isfinite(np.stack(list(v.values()))).all(axis=(0, 2, 3))
    outcome = []
    for name in arms:
        term = v[name][common] - v["base"][common]
        head, shoulder = np.sqrt((term**2).sum(axis=-1).mean(axis=0))
        outcome.append(
            {
                "method": name,
                "head_rmse": head,
                "shoulder_rmse": shoulder,
                "total": len(common),
                "used": int(common.sum()),
            }
        )
    return outcome


def verify_control(root, width):
    job = f"lift{width}"
    source = width == 512
    meta = json.loads((root / job / "protocol.json").read_text())
    final = finished(root, job, thermal=True)
    shifts = cosine.SHIFTS[:1] if source else cosine.SHIFTS
    arms = PAIR[:1] if source else PAIR
    n = len(arms) * len(shifts) * len(grid.CASES)
    if not (
        meta["couple"]
        and meta["confirm"]
        and not meta["dense"]
        and meta["width"] == width
        and meta["height"] == width * 3 // 4
        and meta["seed_offset"] == 51889
        and tuple(meta["methods"]) == arms
        and final["interventions"]["checked"] == n == final["clips"]
        and not final["graphs"]["eager"]
        and not final["release"]
    ):
        raise ValueError("Invalid sampler repeat")
    ref = layout.clips(root, f"confirm{width}", "layout")
    ref = ref.loc[ref.index.get_level_values("shift").isin(shifts)]
    cur = layout.clips(root, job, "layout")
    cohort(cur.reset_index(), key=grid.CASES, shift=shifts)
    compare = ["seed", "offset", "noise_sha", "digest", "full_sha", "latent_sha"]
    if not ref[compare].equals(cur[compare]):
        raise ValueError("Native sampler did not reproduce the size control")
    for name in arms[1:]:
        item = layout.clips(root, job, name)
        if not (
            ref[compare[:3]].equals(item[compare[:3]])
            and (ref.full_sha != item.full_sha).all()
        ):
            raise ValueError("Changed source or no intervention")
    return pd.DataFrame(rows(root / job, "basis.jsonl"))


def measured(root, job, width, control, arms=PAIR):
    measurements = []
    tracks = rows(root / (job + "-sc"), "metrics.jsonl", "clips")
    group = {}
    for r in tracks:
        key = (r["key"], r["shift"])
        group.setdefault(key, {"base": control[key]})[r["method"]] = r
    dev = pd.DataFrame(
        [
            {"key": k, "shift": s, **e}
            for (k, s), records in group.items()
            for e in errors(records, arms)
        ]
    )
    timings, _ = window_trials(
        root, [job], stride=lambda _: 16, reference=arms[0], align=correct
    )
    for name in arms:
        image = layout.measured_grid(root, job, name, job, keys=grid.CASES)
        movement = timings[timings.method.eq(name)].set_index(KEYS)
        if not image.index.equals(movement.index.sort_values()):
            raise ValueError("Methods incomplete")
        data = (
            image.drop(columns=["noise_sha", "digest"])
            .rename(columns={"missing": "shape_missing"})
            .join(movement[grid.FIELDS], validate="1:1")
            .reset_index()
            .assign(width=width, method=name)
        )
        measurements.append(data.merge(dev, on=KEYS + ["method"], validate="1:1"))
    return measurements


def export(root):
    archive = verify_control(root, 512)
    cohort(archive, key=grid.CASES, method=["layout"])
    first = archive.set_index("key").source
    measurements = []
    costs = []
    projections = []
    control = {
        (r["key"], r["shift"]): r
        for r in rows(root / "confirm512-sc", "metrics.jsonl", "clips")
    }
    for width in WIDTHS:
        job = f"lift{width}"
        basis = verify_control(root, width)
        cohort(basis, key=grid.CASES, method=PAIR[1:])
        grouped = basis.groupby("key")
        if not (
            basis.source.eq(basis.key.map(first)).all()
            and grouped.residual.nunique().eq(1).all()
            and grouped.input_hash.nunique().eq(2).all()
            and finished(root, job + "-sc")["common_grid"] == [512, 384]
        ):
            raise ValueError("Inconsistent common coefficients or vision grid")
        projections.append(basis[["key", "method", "low", "high"]].assign(width=width))
        costs.append(pairing(root, job).assign(width=width))
        measurements.extend(measured(root, job, width, control))
    return {
        "coupling_" + key: pd.concat(value, ignore_index=True)
        for key, value in (
            ("images", measurements),
            ("speed", costs),
            ("noise", projections),
        )
    }


def compare(values):
    """Require a per-phase effect against both controls. Group by seed as well."""
    pieces = []
    for region in ("head", "shoulder"):
        table = values.pivot(index=KEYS, columns="method", values=region + "_rmse")
        for base in ("layout", "rotated"):
            diff = table.matched / table[base]
            seed = diff.groupby(level="key").median()
            who = seed.groupby(seed.index.str[-6:]).median()
            pieces.append(
                {
                    "region": region,
                    "control": base,
                    "ratio": diff.median(),
                    "wins": int(diff.lt(1).sum()),
                    "seed_wins": int(seed.lt(1).sum()),
                    "weakest": who.max(),
                    "passes": diff.median() <= 0.9
                    and diff.lt(1).sum() >= 12
                    and who.lt(1).all(),
                }
            )
    return pd.DataFrame(pieces)


def audit(frames, speed, noise, native):
    cohort(frames, method=PAIR, width=WIDTHS, key=grid.CASES, shift=cosine.SHIFTS)
    cohort(speed, method=PAIR, width=WIDTHS)
    cohort(noise, method=PAIR[1:], width=WIDTHS, key=grid.CASES)
    left = native[native.width.isin(WIDTHS) & native["shift"].isin(cosine.SHIFTS)]
    baseline = frames[frames.method.eq("layout")]
    keys = ["width", *KEYS]
    ref = left.set_index(keys).sort_index()
    data = baseline.set_index(keys).sort_index()
    if not (
        all(
            np.isfinite(c.select_dtypes("number")).all().all()
            for c in (speed, noise, frames)
        )
        and ref.index.equals(data.index)
        and np.allclose(
            ref[["offset", "seed", "score640", "score512", *grid.MOTION]],
            data[["offset", "seed", "score640", "score512", *grid.MOTION]],
            atol=0.001,
        )
        and frames.groupby(KEYS)[["seed", "offset", "stress", "quiet_n", "total"]]
        .nunique()
        .eq(1)
        .all()
        .all()
        and frames.groupby(keys).used.nunique().eq(1).all()
        and frames.used.gt(0).all()
        and frames.used.le(frames.total).all()
        and frames[["head_rmse", "shoulder_rmse"]].gt(0).all().all()
        and speed.blocks.eq(80).all()
        and speed.late.gt(0).eq(speed.max_ms.gt(640)).all()
        and noise[["low", "high"]].ge(0).all().all()
        and noise[["low", "high"]].lt(0.004).all().all()
    ):
        raise ValueError("Failed coupling controls")
    tests = []
    for width in WIDTHS:
        values = frames[frames.width.eq(width)]
        coverage = (values.used / values.total).min()
        test = compare(values).assign(width=width, coverage=coverage)
        test["passes"] &= coverage >= 0.90
        tests.append(test)
    return pd.concat(tests, ignore_index=True)
