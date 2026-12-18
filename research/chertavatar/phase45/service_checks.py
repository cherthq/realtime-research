"""Recompute the reported conditional and end-to-end clock denominators."""

import numpy as np
import pandas as pd

from .checks import require


def equal(a, b):
    # Seven significant figures in exported CSVs, millisecond units.
    np.testing.assert_allclose(a, b, atol=0.0015, rtol=3e-6)


def staging(times, pairs, geometry, refs):
    jobs = {"post512"} | {
        f"post{label}{i}" for label in ("", "packed") for i in range(1, 4)
    }
    require(
        len(times) == 192
        and set(times.test) == jobs
        and not times.duplicated(["test", "portrait", "i"]).any()
        and len(pairs) == 7
        and set(pairs.test) == {job + ":fast" for job in jobs},
        "Changed transfer panel",
    )
    for family in (pairs, refs):
        require(
            family.test.is_unique
            and family.n.eq(family.state).all()
            and family.n.eq(family.rgb).all()
            and family.n.gt(0).all(),
            "Invalid hash comparison",
        )
    require(
        not geometry.duplicated(["job", "arm"]).any()
        and geometry.steps.eq(4).all()
        and set(geometry.width) == {512, 640, 768},
        "Incompatible block cost",
    )
    require(
        {"grid512", "grid640", "grid768c", "mem640", "raster512", "gridlight"}
        <= set(geometry.job),
        "Missing resolution control",
    )
    for k in ("ms", "front", "back"):
        known = geometry.dropna(subset=[k + "_max"])
        for _, p in known.iterrows():
            threshold = 1280 if k == "ms" else 640
            late = p[k + "_late"]
            require(
                0 < p[k + "_p50"] <= p[k + "_p95"] <= p[k + "_max"]
                and 0 <= late <= p.blocks
                and (late > 0) == (p[k + "_max"] > threshold),
                "Packet deadline count conflicts with maximum",
            )
    for p in pairs.itertuples():
        test = p.test.split(":")[0]
        ref = p.ref.split(":")[0]
        g = times[times.test == test]
        target = geometry[geometry.job == test].iloc[0]
        require(
            g.ref.eq(ref).all()
            and len(g) == p.n == target.blocks
            and all(set(t.i) == set(range(p.n // 2)) for _, t in g.groupby("portrait"))
            and set(g.portrait) == {"call02", "call07"}
            and p.heads in (1, 2, 3)
            and p.projections == 576 * (4 - p.heads)
            and p.copies == target.switches
            and 0 < p.pinned < 14,
            "Mismatched staged projection",
        )
        equal(p.pinned, target.pinned_gib)
        for suffix in ("_a", "_b"):
            total = g["ms" + suffix]
            front, back = g["front" + suffix], g["back" + suffix]
            equal(front + back, total)
            amounts = [
                "audio_encode",
                "state_prepare",
                "denoise",
                "video_decode",
                "readback_and_history",
                "other",
            ]
            equal(sum(g[k + suffix] for k in amounts), front)
            if suffix == "_b":
                equal(np.quantile(front, 0.95), p.after95)
                equal(target.front_p95, p.after95)
                equal(target.back_p95, p.back95)
                equal(total.median(), target.ms_p50)
                equal(np.maximum(front, back).max(), p.worst)
            else:
                equal(np.quantile(front, 0.95), p.before95)
            late = (front > 640).sum() + (back > 640).sum()
            require(
                late == (p.earlier_late if suffix == "_a" else p.later_late),
                "Lost late packet",
            )
        for col in ["front", "ms", "video_decode", "other", "denoise"]:
            equal(getattr(p, col + "_earlier"), g[col + "_a"].median())
            equal(getattr(p, col + "_later"), g[col + "_b"].median())
            equal(getattr(p, col + "_saving"), (g[col + "_a"] - g[col + "_b"]).median())
        equal(p.residual_drop, g.other_a.median() - g.other_b.median())
        require(
            p.exact == 1
            and bool(p.transfer_ok) == (p.residual_drop >= 10)
            and bool(p.size_ok) == (bool(p.transfer_ok) and p.later_late == 0),
            "Changed eligibility",
        )


def receiver(d, receipts, cuts):
    keys = ["job", "trace", "phase", "cut"]
    require(
        len(d) == 40
        and not d.duplicated(keys).any()
        and len(d[d.cut == 0]) == 24
        and len(d[d.cut == 1]) == 16
        and d["pending"].ge(0).all()
        and d[["pre_ms", "post_ms", "overlap_ms"]].ge(0).all().all()
        and d[d.cut == 0].post_ms.eq(0).all()
        and (d.overlap_ms <= d.pre_ms + 0.002).all()
        and (d.overlap_ms <= d.poll_ms + 0.002).all()
        and ((d.pre_ms > 0) == (d.encoder_late + d.after_encode > 0)).all(),
        "Receiver population or timing changed",
    )
    require(
        not receipts.duplicated(keys + ["tick"]).any()
        and ((receipts.tick - 25) % 16 == 0).all()
        and (((receipts.tick - 25) % 32 == 0) == (receipts.front == 1)).all()
        and ((receipts.supplied // 1920 - 23).clip(0, 16) == receipts.extra_ticks).all()
        and receipts.nonzero.between(
            0, (receipts.supplied - 23 * 1920).clip(0, 16 * 1920)
        ).all()
        and receipts.groupby(keys)
        .size()
        .sort_index()
        .equals(d.set_index(keys).packets.sort_index()),
        "Clock cannot be joined with a published response",
    )
    require(
        len(cuts) == 32
        and cuts.residual.eq(0).all()
        and not cuts.duplicated(["arm", "trace", "phase"]).any()
        and set(cuts.arm) == {"base7", "recode7"}
        and ((cuts.armed & cuts.eligible) == cuts.applied).all()
        and cuts.groupby(["trace", "phase"]).eligible.nunique().eq(1).all(),
        "Incomplete cancellation",
    )
    equal(cuts.old_video_ms + cuts.held_ms, cuts.idle_ms)


def clocks(reports, cases):
    require(
        len(cases) == 60
        and not cases.duplicated(["comparison", "key"]).any()
        and len(reports) == 3
        and set(reports.comparison) == {"whole", "cached", "split"}
        and reports.matched.eq(1648).all(),
        "Public clock incomplete",
    )
    counts = cases.pivot(index="key", columns="comparison", values="blocks")
    require(
        len(counts) == 20
        and counts.nunique(axis=1).eq(1).all()
        and not counts.isna().any().any(),
        "Public inputs differ",
    )
    for p in reports.itertuples():
        z = cases[cases.comparison == p.comparison]
        require(
            z.blocks.sum() == p.matched
            and p.cases == len(z)
            and p.packets == p.matched * (2 if p.comparison == "split" else 1)
            and p.late_a == z.late_a.sum()
            and p.late_b == z.late_b.sum()
            and p.lo <= p.ratio <= p.hi
            and (p.comparison == "cached" or p.matches_prior == p.matched),
            "Public result differs from individual trials",
        )
        # Labels round time statistics and ratios independently.
        np.testing.assert_allclose(z.median_a / z.median_b, z.ratio, rtol=0.0002)
        equal(p.worst, z.ratio.min())
        equal(p.ratio, z.ratio.median())


def audit(root):
    def group(names):
        return (pd.read_csv(root / (file + ".csv")) for file in names.split())

    staging(*group("staging_times staging geometry grid_matches"))
    receiver(*group("polling dispatch sink_repairs"))
    clocks(*group("external_speed external_rates"))
    print("Verified 192 staging pairs, 40 dispatch traces and 60 public timing panels")
