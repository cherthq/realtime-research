"""Audit the receiver, decoded video and exposure tables using no model or private data."""

import numpy as np
import pandas as pd


def require(valid, message):
    if not valid:
        raise ValueError(message)


def receiver(root):
    d = pd.read_csv(root / "turns.csv")
    columns = ["voice_ms", "context_slot_ms", "compute_ms", "delivery_ms", "play_ms"]
    require(
        len(d) == 110 and not d.duplicated(["job", "mode", "name", "phase"]).any(),
        "Missing or repeated audio turn",
    )
    require(np.isfinite(d[columns]).all().all(), "Incomplete timings")
    np.testing.assert_allclose(d[columns].sum(axis=1), d.delay_ms, atol=0.01)
    require(
        d.exact.eq(True).all()
        and d[["overlap_ms", "inserted_ms", "resample_changed"]].eq(0).all().all(),
        "Receiver speech changed",
    )
    paired = pd.read_csv(root / "delay.csv")
    for row in paired.itertuples():
        group = d[(d.job == row.job) & (d.name == row.trace)]
        clock = group.pivot(index="phase", columns="mode", values="delay_ms")
        delta = clock[row.arm] - clock[row.reference]
        require(
            len(delta) == delta.count() == row.phases
            and (delta < -0.01).sum() == row.faster
            and (delta > 0.01).sum() == row.slower,
            "Wrong offset counts",
        )
        np.testing.assert_allclose(
            [delta.median(), delta.mean(), delta.max()],
            [row.median_delta, row.mean_delta, row.worst_delta],
            atol=0.01,
        )
    gaps = pd.read_csv(root / "excursion.csv")
    require(
        len(gaps) == 128
        and not gaps.duplicated(["name", "mode", "phase", "window", "mirror"]).any()
        and set(gaps.window) == {"prior", "stale", "hold", "idle"}
        and set(gaps.mirror) == {0, 1}
        and (gaps.tracked <= gaps.frames).all()
        and (gaps.open_ms <= gaps.tracked * 40).all(),
        "Bad interruption frames",
    )
    require(gaps.excursion.notna().equals(gaps.tracked.ge(3)), "Untracked excursion")


def clocks(d):
    require(d.job.is_unique, "Repeated movie")
    expected = d.sw_us.eq(0) & d.hw_us.eq(0)
    require(
        expected.equals(d.clock_ok) and d.sw_us.ge(0).all() and d.hw_us.ge(0).all(),
        "Unqualified movie clock",
    )
    fields = [
        "chert_rate",
        "chert_s",
        "active_s",
        "vendor_gen_rate",
        "vendor_gen_s",
        "front_late",
        "block_late",
        "p50",
        "p95",
        "min_slack_ms",
    ]
    blank = d.loc[~expected, [k for k in fields if k in d]]
    require(blank.isna().all().all(), "Timing claim on thermally invalid run")


def motion_picture(root):
    def get(name):
        return pd.read_csv(root / (name + ".csv"))

    m = get("movies")
    clocks(m)
    require(len(m) == 8 and m.frames.eq(2001).all(), "Missing continuous comparison")
    f = get("films").set_index("job")
    v = get("film_images")
    s = get("film_sync")
    require(
        f.index.is_unique and set(f.index) == set(m.job) == set(v.job) == set(s.job),
        "Missing movie",
    )
    require(not s.duplicated(["job", "at", "injected"]).any(), "Duplicate offset")
    require(not v.duplicated(["job", "at"]).any(), "Duplicate image measurements")
    for job, row in f.iterrows():
        q = v[v.job == job]
        curve = s[s.job == job].pivot(index="at", columns="injected", values="lag_ms")
        require(set(curve.columns) == {-120, 0, 120}, "Missing sync injection")
        require(
            set(q["at"]) == set(curve.index) == set(range(0, 2000, 250)), "Bad bins"
        )
        ok = curve.dropna()
        lag = curve[0].dropna()
        require(
            len(lag) == row.scored and len(ok) == row.offset_controls, "Missing offsets"
        )
        np.testing.assert_allclose(
            [
                q["size"].sum(),
                q.samples.sum(),
                np.average(q.musiq, weights=q.samples),
                q.dark.sum(),
                q.black.sum(),
                q.still.sum(),
                lag.abs().mean(),
                lag.median(),
                (ok[120] - ok[-120]).median(),
            ],
            [
                row.frames_checked,
                row.pictures,
                row.musiq,
                row.dark,
                row.black,
                row.repeats,
                row.mean_abs,
                row.median_lag,
                row.span_ms,
            ],
            atol=0.001,
        )


def duration(root, transfer=True):
    x = pd.read_csv(root / "exposure.csv")
    d = pd.read_csv(root / "guard.csv").set_index("job")
    require(d.index.is_unique and x.name.is_unique, "One observation per recording")
    require(set(x.name) == set(d.index), "Mismatched trajectories")
    require(d.frames.eq(45024).all() and d.n.eq(1407).all(), "Incomplete long session")
    require(
        (
            (d.dark_ticks >= d.black_ticks)
            & (d.dark_ticks <= d.frames)
            & (d.black_ticks >= 0)
        ).all(),
        "Invalid exposure counts",
    )
    require(
        x.groupby("pair").size().eq(2).all()
        and x.groupby("pair").key.nunique().eq(1).all()
        and x.groupby("pair").seed.nunique().eq(1).all(),
        "Inconsistent pair assignment",
    )
    if transfer:
        ids = {f"long{tag}{i:02}" for i in range(1, 11) for tag in "cx"}
        ids.remove("longx01")
        ids.add("longx01r")
        require(
            ids <= set(x.name) and "longx01" not in set(x.name),
            "Missing long confirmation or invalid pre-action baseline",
        )
        trace = pd.read_csv(root / "allocator.csv").set_index("name")
        require(
            trace.index.is_unique
            and set(trace.index)
            == {"longc01", "longx01", "allocbase", "allocopen", "longx01r"},
            "Incomplete allocator controls",
        )
        require(
            trace.opening.eq(25).all()
            and trace.loc["allocopen", "same_origin"] == 25
            and trace.loc["allocopen", "decoder"] < 90
            and trace.loc["longx01", "common_prefix"]
            < trace.loc["longx01", "before_action"]
            and trace.loc["longx01r", "common_prefix"]
            >= trace.loc["longx01r", "before_action"]
            > 0,
            "Invalid rerun eligibility",
        )
    for left, right in [
        ("dark_ticks", "dark_s"),
        ("black_ticks", "almost_black_s"),
        ("dark_max_ticks", "longest_dark_s"),
    ]:
        np.testing.assert_allclose(d.loc[x.name, left] / 25, x[right], atol=1e-4)
    motion = pd.read_csv(root / "lit_motion.csv")
    require(
        not motion.duplicated(["base", "arm", "key", "lag"]).any()
        and motion.groupby(["arm", "base"])
        .lag.apply(lambda q: set(q) == {8, 32, 64})
        .all()
        and (motion.paired <= motion.bright).all()
        and (motion.bright <= motion.possible).all(),
        "Bad trajectory count",
    )
    clean = motion.dropna(subset=["a", "b", "ratio"])
    np.testing.assert_allclose(clean.b / clean.a, clean.ratio, atol=2e-5)


def audit(root):
    receiver(root)
    motion_picture(root)
    duration(root)
