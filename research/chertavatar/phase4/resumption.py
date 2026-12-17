"""Does quiet feedback change the very next motion, or just later history?

These are paired measurements of aperture, not phonetic alignment. The first
intervention has an exact untreated prefix. Later pauses are free-running.
"""

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort
from phase3.voice_clock import DIGITAL, mask

from . import rhythm as r

JOBS = (r.ADAPT, r.base.REPEAT)
WINDOW = 14


def starts():
    """First uninterrupted energetic segment after at least 2 s of digital rest."""
    signal = mask(r.N)
    pcm = mask(r.N, DIGITAL)
    return tuple(
        i
        for i in range(51, len(signal) - WINDOW + 1)
        if signal[i]
        and not signal[i - 1]
        and not pcm[i - 51 : i - 1].any()
        and signal[i : i + WINDOW].all()
    )


def measure(gaps, actions, boundaries):
    """One row per full restart. Include untouched cells and the matching controls."""
    if (
        gaps.shape != (32 * r.N, 2)
        or not np.isfinite(gaps).all()
        or np.min(gaps) < 0
        or np.any(np.diff(actions) <= 0)
        or any(i % 16 or i < 16 or i + 16 > len(gaps) for i in actions)
    ):
        raise ValueError("Incomplete aperture sequence or unordered decisions")
    arm = np.asarray(actions, int)
    first = arm[0] if len(arm) else len(gaps)
    # Adjacent identical raw pictures must agree before the first intervention.
    if not np.array_equal(gaps[:first, 0], gaps[:first, 1]):
        raise ValueError("Difference before the first cue")
    prev = 0
    for begin in boundaries:
        group = arm[(arm >= prev) & (arm < begin)]
        if len(group) and group[-1] + 23 > begin:
            raise ValueError("Intervention overlaps voiced context")
        # Measurements on the first changed half of this pause. Only the first
        # changed half overall is guaranteed to have identical prior history.
        peak = np.quantile(gaps[begin : begin + WINDOW], 0.90, axis=0)
        t = int(group[0]) if len(group) else -1
        initial = gaps[t : t + 16].mean(0) if t >= 0 else [0, 0]
        yield {
            "tick": begin,
            "first": t,
            "count": len(group),
            "from_equal": t == first,
            "untreated": initial[0],
            "treated": initial[1],
            "reference": peak[0],
            "trial": peak[1],
        }
        prev = begin


def export(root, job):
    data = pd.DataFrame(rows(root / (job + "-sc"), "tracks.jsonl", "frames"))
    control = pd.DataFrame(rows(root / job, "actions.jsonl"))
    states = pd.DataFrame(rows(root / job, "blocks.jsonl", "n"))
    grid = states.pivot(
        index=["portrait", "i"], columns="method", values=["sound", "latent", "noise"]
    )
    if not all(grid[k].nunique(axis=1).eq(1).all() for k in ("sound", "noise")):
        raise ValueError("Changed random stream or generated audio state")
    data["tick"] = 32 * data.i + data.j
    output = []
    for k, group in data.groupby("key"):
        wide = group.pivot(index="tick", columns="method", values="gap").sort_index()
        for m in r.ARMS[1:]:
            x = wide[["fixed", m]].to_numpy(float)
            ticks = control.loc[
                control.key.eq(k) & control.method.eq(m) & control.armed, "tick"
            ]
            for row in measure(x, ticks.sort_values().to_numpy(int), starts()):
                state = grid.latent.loc[(k, row["tick"] // 32 - 1)]
                output.append(
                    dict(
                        job=job,
                        key=k,
                        method=m,
                        latent_changed=state[m] != state.fixed,
                        **row,
                    )
                )
    return pd.DataFrame(output)


def check(frame, decisions):
    expected = starts()
    cohort(frame, job=JOBS, key=r.base.PEOPLE, method=r.ARMS[1:], tick=expected)
    values = frame[["untreated", "treated", "reference", "trial"]]
    if (
        expected != (98, 418, 578, 738)
        or not np.isfinite(values).all().all()
        or values.lt(0).any().any()
        or (values[["reference", "trial"]] <= 0).any().any()
        or not frame["count"].eq(0).eq(frame["first"].eq(-1)).all()
        or values[frame["first"].eq(-1)][["untreated", "treated"]].ne(0).any().any()
    ):
        raise ValueError("Unmatched restart windows")
    summary = []
    for (job, method), trial in frame.groupby(["job", "method"]):
        src = decisions[job]
        fired = src[src.armed & src.method.eq(method)].groupby("key").tick.apply(list)
        for k, g in trial.groupby("key"):
            switches = sorted(fired.get(k, []))
            prev = 0
            for row in g.sort_values("tick").itertuples():
                event = [j for j in switches if prev <= j < row.tick]
                if (
                    len(event) != row.count
                    or row.first != min(event, default=-1)
                    or row.from_equal != (bool(event) and row.first == switches[0])
                    or not any(j < row.tick for j in switches)
                    and (row.latent_changed or row.reference != row.trial)
                ):
                    raise ValueError("Mismatched intervention or altered control")
                prev = row.tick
        initial = trial[trial.from_equal]
        ratio = trial.trial / trial.reference
        summary.append(
            {
                "job": job,
                "method": method,
                "first": len(initial),
                "lower": (initial.treated < initial.untreated).sum(),
                "delta": (initial.treated - initial.untreated).median(),
                "changed": trial.latent_changed.sum(),
                "below": (ratio < 0.85).sum(),
                "above": (ratio > 1.15).sum(),
                "minimum": ratio.min(),
                "maximum": ratio.max(),
                "lost": ((trial.reference >= 0.08) & (trial.trial < 0.08)).sum(),
            }
        )
    return pd.DataFrame(summary)


def paths(root):
    """Aggregate aperture, never export the generated frames or checkpoint tensors."""
    import json

    from phase3.records.common import finished

    from . import passage
    from .trajectory import roster

    records = []
    for job, original in passage.SOURCE.items():
        proof = finished(root, job, thermal=True)
        meta = json.loads((root / job / "protocol.json").read_text())
        if (
            proof["n"] != 480
            or proof["release"]
            or proof["graphs"]["eager"]
            or not meta["isolate"]
            or meta["study"] != original
            or meta["seed"] != roster(original)[2]
        ):
            raise ValueError("Failed to reproduce the required trajectories")
        for a in rows(root / job, "origins.jsonl"):
            traces = np.array(
                [a[k] for k in ("fixed", "generate", "decode", "level")], float
            )
            if traces.shape != (4, WINDOW):
                raise ValueError("Restart length changed")
            for j, (x, y, z, w) in enumerate(traces.T):
                records.append(
                    {
                        "job": original,
                        "key": a["key"],
                        "tick": a["tick"],
                        "sample": j,
                        "changed": a["changed"],
                        "fixed": x,
                        "generate": y,
                        "decode": z,
                        "level": w,
                    }
                )
    return pd.DataFrame(records)


def differences(data):
    """Compare both restorations in each direction. Group by restart before ranking."""
    ids = ["job", "key", "tick"]
    cohort(data, job=JOBS, key=r.base.PEOPLE, tick=starts(), sample=range(WINDOW))
    if (
        not np.isfinite(data[["fixed", "generate", "decode", "level"]]).all().all()
        or data[["fixed", "generate", "decode", "level"]].lt(0).any().any()
        or data.groupby(ids).changed.nunique().ne(1).any()
    ):
        raise ValueError("Incomplete history exchange")
    # With neither state changed, crossing the two identical histories is
    # a deliberate null test for hidden mutation between runs.
    same = data.loc[~data.changed, ["fixed", "generate", "decode", "level"]]
    if same.nunique(axis=1).ne(1).any():
        raise ValueError("Swapping identical histories changed the measurement")
    effect = data[ids].assign(
        denoise=data.generate - data.fixed,
        decode=data.decode - data.fixed,
        restore_motion=data.decode - data.level,
        restore_pixels=data.generate - data.level,
        combined=data.level - data.fixed,
        interaction=data.level - data.generate - data.decode + data.fixed,
    )
    rms = effect.set_index(ids).pow(2).groupby(level=ids).mean().pow(0.5)
    peaks = data.groupby(ids)[["fixed", "level"]].quantile(0.90)
    return rms.join(peaks).join(data.groupby(ids).changed.first()).reset_index()


def mediation(data, starts_table):
    results = differences(data)
    matches = results.merge(
        starts_table.query("method=='level'"), on=["job", "key", "tick"], validate="1:1"
    )
    # The two independent readers use float and double pixel coordinates.
    if (
        len(matches) != len(results)
        or matches.changed.ne(matches.latent_changed).any()
        or not np.allclose(matches.fixed, matches.reference, atol=2e-5)
        or not np.allclose(matches.level, matches.trial, atol=2e-5)
    ):
        raise ValueError("Restart controls differ from original experiment")
    summary = []
    for job, cells in results.groupby("job"):
        used = cells[cells.changed]
        if not len(used):
            raise ValueError("No exposed samples to compare")
        for name, x, y in [
            ("introduce", used.denoise, used.decode),
            ("remove", used.restore_motion, used.restore_pixels),
        ]:

            def stronger(a, b):
                return (
                    a.median() > 0
                    and a.median() >= 2 * b.median()
                    and (a > b).mean() >= 0.75
                )

            summary.append(
                {
                    "job": job,
                    "method": name,
                    "changed": len(used),
                    "motion": x.median(),
                    "pixels": y.median(),
                    "total": used.combined.median(),
                    "interact": used.interaction.median(),
                    "wins": (x > y).sum(),
                    "tied": (x == y).sum(),
                    "model": stronger(x, y),
                    "decoder": stronger(y, x),
                }
            )
    return pd.DataFrame(summary)


def timecourse(data):
    """Follow-up with equal portrait weight and both directions of the swap.

    Each of the two paths can be introduced to a control history or removed
    from a guided one. Average their squared effects *before* taking the root.
    Keep restarts within people. Unexposed restarts are checked by differences.
    """
    differences(data)
    exposed = data.loc[data.changed].copy()
    exposed["generation"] = 0.5 * (
        (exposed.generate - exposed.fixed) ** 2 + (exposed.level - exposed.decode) ** 2
    )
    exposed["decoder"] = 0.5 * (
        (exposed.decode - exposed.fixed) ** 2 + (exposed.level - exposed.generate) ** 2
    )
    measures = ["generation", "decoder"]
    index = ["job", "key", "tick"]

    def average(t):
        x = t.groupby(index)[measures].mean() ** 0.5
        # A person may supply one or four restarts, all on the same speech.
        return x.groupby(level=["job", "key"]).median()

    halves = []
    for title, part_data in (
        ("first", exposed[exposed["sample"] < 7]),
        ("last", exposed[exposed["sample"] >= 7]),
        ("all", exposed),
    ):
        for job, part in average(part_data).groupby(level="job"):
            if len(part) == 0:
                raise ValueError("No changed restart")
            choices = part.generation > part.decoder
            halves.append(
                dict(
                    job=job,
                    window=title,
                    portraits=len(part),
                    wins=int(choices.sum()),
                    **part.median().to_dict(),
                )
            )
    lines = exposed.assign(**{key: exposed[key] ** 0.5 for key in measures})
    lines = (
        lines.groupby(["job", "key", "sample"])[measures]
        .median()
        .groupby(level=["job", "sample"])
        .median()
    )
    return lines.reset_index(), pd.DataFrame(halves)
