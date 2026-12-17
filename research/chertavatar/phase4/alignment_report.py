"""Measure color estimates against known perturbations and unwarped displays."""

import itertools

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.axis_design import CONFIRM
from phase3.records.common import cohort

from .alignment import DIAGONALS, METHODS
from .color_watch import JOBS
from .face_policy import ABLATIONS, GRID, LAYER_MODES
from .palette import CASTS, GAINS, MOTIONS, PORTRAITS, SHIFTS
from .propagation_design import TRIALS


def cells(values):
    groups = ["job", "key", "mode", "challenge", "method"]
    subjects = [CONFIRM[name][0] for name in TRIALS]
    motion = [("still", 0), *itertools.product(MOTIONS[1:], SHIFTS)]
    extra = [("integer" if i < 4 else "fraction", i) for i in range(len(DIAGONALS))]
    expect = []
    for name, who, patterns, tests in (
        ("initial", PORTRAITS, motion, CASTS),
        ("check", subjects, extra, (*CASTS, "vertical")),
    ):
        shifts = [("none", 0), *itertools.product(tests[1:], GAINS)]
        expect.extend(
            (name, k, m, d, c, l, r)
            for k, (m, d), (c, l), r in itertools.product(
                who, patterns, shifts, METHODS
            )
        )
    ids = ["job", "key", "mode", "offset", "challenge", "level", "method"]
    if not (
        sorted(values[ids].itertuples(index=False, name=None)) == sorted(expect)
        and np.isfinite(values.select_dtypes("number")).all().all()
        and values.groupby(ids[:-1])[["target", "dx", "dy"]].nunique().eq(1).all().all()
        and values[["target", "energy"]].ge(0).all().all()
        and (values["dot"] ** 2 <= values.energy * values.target * 1.00001 + 1e-7).all()
    ):
        raise ValueError("Mismatched geometry or imposed change")
    return (
        values.assign(active=values.energy.gt(1e-6))
        .groupby(groups, as_index=False)
        .agg(
            active=("active", "sum"),
            n=("dx", "size"),
            energy=("energy", "sum"),
            projection=("dot", "sum"),
            power=("target", "sum"),
        )
    )


def audit(a, reference):
    for name, who, patterns, tests, number in (
        ("initial", PORTRAITS, MOTIONS, CASTS, 4),
        (
            "check",
            [CONFIRM[n][0] for n in TRIALS],
            ("fraction", "integer"),
            (*CASTS, "vertical"),
            4,
        ),
    ):
        g = a[a.job.eq(name)]
        cohort(g, key=who, mode=patterns, challenge=tests, method=METHODS)
        expected = np.where(g["mode"].eq("still"), 1, number) * np.where(
            g.challenge.eq("none"), 1, len(GAINS)
        )
        if not g.n.eq(expected).all():
            raise ValueError("Incorrect support")
    names = ["key", "mode", "challenge"]
    control = a[a.job.eq("initial") & a.method.eq("fixed")].set_index(names)
    expected = reference.groupby(names)[["dot", "energy", "target"]].sum().sort_index()
    if not (
        set(a.job) == {"check", "initial"}
        and np.isfinite(a.select_dtypes("number")).all().all()
        and a.active.between(0, a.n).all()
        and a[["power", "energy"]].ge(0).all().all()
        and (a.projection**2 <= a.energy * a.power * 1.00001 + 1e-6).all()
        and np.allclose(
            control.sort_index()[["projection", "energy", "power"]],
            expected,
            rtol=2e-5,
            atol=1e-5,
        )
    ):
        raise ValueError("Unexpected control or invalid alignment scores")
    data = a[~a["mode"].eq("still")]
    b = data.groupby(["job", "challenge", "method"])[
        ["active", "n", "projection", "power", "energy"]
    ].sum()
    ctrl = b.xs("fixed", level="method")
    b["error"] = (b.power + b.energy - 2 * b.projection) / b.n
    b["remaining"] = b.energy / ctrl.energy
    b["response"] = b.projection / ctrl.projection.where(ctrl.projection > 1e-5)
    b["relative"] = b.error / b.error.xs("fixed", level="method")
    return b.reset_index()


def display(x):
    if set(x.job) != set(JOBS):
        raise ValueError("Missing picture comparison")
    for job, (who, n) in JOBS.items():
        cohort(x[x.job.eq(job)], key=who, i=range(2 * n), method=["fixed", "shift"])
    index = ["job", "key", "i"]
    methods = [
        x[x.method.eq(name)].set_index(index).sort_index()
        for name in ("fixed", "shift")
    ]
    own, new = methods
    tags = [
        "moves",
        "changed",
        "dx",
        "dy",
        "inside",
        "inside_new",
        "outside",
        "outside_new",
    ]
    if not (
        np.isfinite(x.select_dtypes("number")).all().all()
        and x.moves.eq(x.dx.ne(0) | x.dy.ne(0)).all()
        and x[["tail", "chroma", "step"]].ge(0).all().all()
        and (x["tail"] >= x.chroma).all()
        and own[tags].equals(new[tags])
        and x[x.moves.eq(0)].changed.eq(False).all()
        and own[own.moves.eq(0)][["tail", "chroma", "y"]].equals(
            new[new.moves.eq(0)][["tail", "chroma", "y"]]
        )
    ):
        raise ValueError("Unregistered display pair")
    group = ["job", "key", "method"]
    result = x.groupby(group).agg(
        shifts=("moves", "sum"),
        frames=("moves", "size"),
        edits=("changed", "sum"),
        step95=("step", lambda t: t.iloc[1:].quantile(0.95)),
    )
    end = (
        x[(x.job.eq("face")) | x.i.ge(386)]
        .groupby(group)[["chroma", "tail", "y"]]
        .median()
    )
    return result.join(end).reset_index()


def raw(x):
    cohort(x, job=TRIALS, i=range(240))
    if not (
        np.isfinite(x.select_dtypes("number")).all().all()
        and x.key.eq(x.job.map({k: v[0] for k, v in CONFIRM.items()})).all()
        and x[
            [
                "inside",
                "outside",
                "inside_new",
                "outside_new",
                "peak",
                "after",
                "change",
            ]
        ]
        .ge(0)
        .all()
        .all()
        and x.fraction.between(0.01, 0.6).all()
        and x.moves.between(0, 1).all()
        and x[x.moves.eq(0)].change.eq(0).all()
        and x.peak.le(0.21 * 36 + 0.001).all()
        and x.after.le(0.21 * 36 + 0.001).all()
    ):
        raise ValueError("Invalid input controls")
    a = x.assign(
        active=x.peak.gt(0),
        adjusted=x.after.gt(0),
        face=x.inside * x.fraction,
        other=x.outside * (1 - x.fraction),
    )
    result = a.groupby("job").agg(
        active=("active", "sum"),
        adjusted=("adjusted", "sum"),
        moves=("moves", "mean"),
        change=("change", "mean"),
        area=("fraction", "mean"),
        face=("face", "sum"),
        other=("other", "sum"),
    )
    result["share"] = result.face / (result.face + result.other).replace(0, np.nan)
    return result


def export(root):
    h = pd.DataFrame(rows(root / "colorwatch", "trace.jsonl", "rows"))
    primary = pd.DataFrame(rows(root / "facewatch", "trace.jsonl", "rows"))
    second = pd.DataFrame(rows(root / "facegrid", "trace.jsonl", "rows"))
    third = pd.DataFrame(rows(root / "faceparts", "trace.jsonl", "rows"))
    return {
        "alignment": cells(
            pd.DataFrame(rows(root / "alignment", "planes.jsonl", "rows"))
        ),
        "face_color": faces(primary, h),
        "face_grid": faces(second, primary, grid=True),
        "face_parts": faces(third, second, ablate=True),
        "color_parts": color_groups(third),
        "camera_motion": h,
        "color_input": pd.DataFrame(rows(root / "shifts", "trace.jsonl", "rows")),
    }


def faces(x, prior, *, grid=False, ablate=False):
    tags = ["job", "key", "i"]
    metrics = ["step", "chroma", "tail", "y", "asymmetry"]
    for job, (keys, n) in JOBS.items():
        cohort(
            x[x.job.eq(job)],
            key=keys,
            method=["fixed", *(ABLATIONS if ablate else GRID if grid else LAYER_MODES)],
            i=range(2 * n),
        )

    def control(d):
        return (
            d[
                d.method.isin(
                    ["fixed", "softWide"]
                    if ablate
                    else ["fixed", "track"]
                    if grid
                    else ["fixed"]
                )
            ]
            .set_index(tags + ["method"])[metrics]
            .sort_index()
        )

    if not (
        set(x.job) == set(JOBS)
        and x.groupby(tags)[["level", "dx", "dy", "quality"]]
        .nunique()
        .eq(1)
        .all()
        .all()
        and not x[x.method.eq("fixed")].changed.any()
        and np.isfinite(x.select_dtypes("number")).all().all()
        and control(x).equals(control(prior))
        and x[[*metrics, "detail"]].ge(0).all().all()
        and x["tail"].ge(x.chroma).all()
    ):
        raise ValueError("Unmatched trajectory or incomplete face scores")
    keys = ["job", "key", "method"]
    g = x.groupby(keys)
    result = g.agg(
        n=("i", "size"),
        changed=("changed", "sum"),
        dx=("dx", lambda s: s.abs().median()),
        dy=("dy", lambda s: s.abs().median()),
        detail=("detail", "median"),
        shift=("quality", "median"),
    )
    result["step95"] = x[x.i.ne(0)].groupby(keys).step.quantile(0.95)
    result = result.join(
        x[x.job.eq("face") | x.i.ge(386)]
        .groupby(keys)[["tail", "chroma", "y"]]
        .median()
    )
    return qualify(result.reset_index(), grid=grid, ablate=ablate)


def qualify(frame, *, grid, ablate=False):
    for job, (keys, n) in JOBS.items():
        part = frame[frame.job.eq(job)]
        cohort(
            part,
            key=keys,
            method=["fixed", *(ABLATIONS if ablate else GRID if grid else LAYER_MODES)],
        )
        if not part.n.eq(2 * n).all():
            raise ValueError("Wrong sample count")
    if not (
        set(frame.job) == set(JOBS)
        and frame.changed.between(0, frame.n).all()
        and frame.loc[frame.method.eq("fixed"), "changed"].eq(0).all()
        and np.isfinite(frame.select_dtypes("number")).all().all()
        and frame[["chroma", "tail", "y", "detail", "step95"]].gt(0).all().all()
    ):
        raise ValueError("Invalid portrait color series")
    result = frame.set_index(["job", "key", "method"])
    b = result.xs("fixed", level="method")
    p = result[["chroma", "tail", "step95", "detail", "y"]]
    r = p.div(b[p.columns])
    result["ok"] = (
        r.chroma.le(1.05)
        & r["tail"].le(1.05)
        & r.step95.le(1.05)
        & r.detail.ge(0.95)
        & r.y.le(1.05)
    )
    result["tail_win"] = r["tail"] < 1
    return result.reset_index()


def select(primary, alternative, *, ablate=False):
    both = []
    for x, grid in ((primary, False), (alternative, True)):
        flags = ["ok", "tail_win"]
        check = qualify(
            x.drop(columns=flags), grid=(ablate != grid), ablate=ablate and grid
        )
        if not x[flags].equals(check[flags]):
            raise ValueError("Appearance check changed")
        both.append(
            x[x.method.isin(["fixed", "softWide" if ablate else "track"])]
            .sort_values(["job", "key", "method"])
            .reset_index(drop=True)
        )
    pd.testing.assert_frame_equal(*both, check_exact=True)
    clips = alternative[alternative.job.eq("face")]
    long = alternative[~alternative.job.eq("face")].set_index(["job", "method"])
    baseline = long.xs("fixed", level=1)[["chroma", "tail"]]
    stats = []
    for name in ABLATIONS if ablate else GRID:
        part = long.xs(name, level=1)
        ratios = part[["chroma", "tail"]].div(baseline)
        short = clips[clips.method.eq(name)]
        wins = short.tail_win.sum()
        ok = short.ok.all() and part.ok.all()
        mark = ratios.loc["longface"]
        stats.append(
            {
                "method": name,
                "central": mark.chroma,
                "worst": mark["tail"],
                "limit": ratios["tail"].max(),
                "wins": wins,
                "kept": int(short.ok.sum()),
                "passed": bool(ok and wins >= 6 and mark.max() <= 0.90),
            }
        )
    return pd.DataFrame(stats).sort_values(
        ["passed", "limit"], ascending=[False, True], kind="stable"
    )


def color_groups(data):
    cols = [k for k in data if k.startswith(("top_", "middle_"))]
    if len(cols) != 10 or not (
        data[cols].ge(0).all().all()
        and data.groupby(["job", "key", "i"])[["top_edges", "middle_edges"]]
        .nunique()
        .eq(1)
        .all()
        .all()
        and data.loc[data.method.eq("fixed"), "top_error"]
        .ge(data.loc[data.method.eq("fixed"), "middle_error"])
        .all()
    ):
        raise ValueError("Wrong localization sample")
    last = data[data.job.eq("face") | data.i.ge(386)]
    return last.groupby(["job", "key", "method"], as_index=False)[cols].mean()


def localized(frame):
    for job, (who, _) in JOBS.items():
        cohort(frame[frame.job.eq(job)], key=who, method=["fixed", *ABLATIONS])
    if not (
        set(frame.job) == set(JOBS)
        and frame.filter(regex="_(edges|saturation)$").le(1).all().all()
        and frame.select_dtypes("number").ge(0).all().all()
        and np.allclose(frame.top_edges * 5 + frame.middle_edges * 94, 50)
    ):
        raise ValueError("Wrong color grid")
    return frame[frame.job.eq("longface")].set_index("method").iloc[:, 2:]
