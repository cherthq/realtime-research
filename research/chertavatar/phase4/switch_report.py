"""Within-turn and history effects of three matched visual conditioning reads."""

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort, finished

from . import repeated_report as rr
from .attribution import AT, BLOCKS, SIDE, SOURCES, prefix, route
from .color_watch import read
from .natural import PORTRAITS
from .trajectory_report import PEOPLE

BASE = {"switches": "continuous", "switches2": "replica"}
FIELDS = ["long", "above", "active", "first", "last", "lost"]
GROUP = ["job", "key", "branch"]
PARTS = (-1, 0, 1, 2)
LEVEL = 0.08


def segments(series):
    """A pause and its immediately preceding/following speech stay together."""
    shown, ms, q, active, first, last = rr.windows()
    owner = np.searchsorted(np.array(BLOCKS) * 32, shown, side="right") - 1
    values = series[shown]
    valid = np.isfinite(values)
    low = values <= LEVEL
    gaps = []
    for i in PARTS:
        local = owner == i
        runs = rr.episodes.events(q & valid & ~low & local, ms)
        gaps.append(
            {
                "event": i,
                "long": int(runs[runs >= 160].sum()),
                "above": int(runs.sum()),
                "active": int((low & active & local).sum()),
                "first": int((low & first & local).sum()),
                "last": int((low & last & local).sum()),
                "lost": int((~valid & local).sum()),
            }
        )
    full = next(row for row in rr.measure(series) if row["threshold"] == LEVEL)
    if any(sum(v[k] for v in gaps) != full[k] for k in FIELDS):
        raise ValueError("Cut through a measured opening")
    return gaps


def guards(root, job):
    records = read(root / job / "blocks.jsonl", ("portrait", "method", "i"))
    ref = read(root / SOURCES[job] / "blocks.jsonl", ("portrait", "method", "i"))
    stats = finished(root, job, thermal=True)
    if len(records) != stats["n"] or len(records) != len(PEOPLE) * sum(
        prefix(i) + 1 for i in range(rr.N)
    ):
        raise ValueError("Incomplete branch tree")
    for who in PEOPLE:
        for i in range(rr.N):
            first = {}
            for branch in range(prefix(i) + 1):
                item = records[who, branch, i]
                parent, on = route(i, branch)
                prior = ref[who, SIDE[0], i]
                if not (
                    parent == item["parent"]
                    and on == item["active"]
                    and all(item[k] == prior[k] for k in ("noise", "sound"))
                    and first.setdefault(parent, item["first"]) == item["first"]
                ):
                    raise ValueError("Different fork, prefix or stimulus")
                if branch in (0, prefix(i)):
                    original = ref[who, SIDE[int(branch != 0)], i]
                    if any(item[k] != original[k] for k in ("latent", "sha")):
                        raise ValueError("Failed to recover prior trajectory")


def assemble(gops):
    """Each independently encoded pair is reused only up to its last decision."""
    expected = {
        (who, k, i)
        for who in PEOPLE
        for i in range(0, rr.N, 2)
        for k in range(prefix(i + 1) + 1)
    }
    seen = {}
    for x in gops:
        marker = (x["key"], x["branch"], x["i"])
        if (
            marker not in expected
            or not all(len(x[k]) == 64 for k in (*rr.PANELS, "light"))
            or x["bytes"] <= 0
        ):
            raise ValueError("Wrong coded trajectory")
        seen[marker] = x
        expected.remove(marker)
    if expected:
        raise ValueError("Missing coded trajectories")
    for who in PEOPLE:
        for branch in range(8):
            group = [seen[who, branch & prefix(i + 1), i] for i in range(0, rr.N, 2)]
            combined = {
                k: np.asarray([v for x in group for v in x[k]], float)
                for k in (*rr.PANELS, "light")
            }
            yield who, branch, sum(x["bytes"] for x in group), combined


def export(root):
    measures = []
    frames = []
    for job in SOURCES:
        guards(root, job)
        packages = rows(root / (job + "-sc"), "track.jsonl", "rows")
        for who, branch, size, series in assemble(packages):
            key = {"job": job, "key": who, "branch": branch}
            steps = np.abs(np.diff(series["light"]))[15::16]
            frames.append({**key, "bytes": size, "seam": np.quantile(steps, 0.95)})
            for panel in rr.PANELS:
                for part in segments(series[panel]):
                    measures.append({**key, "panel": panel, **part})
    return {
        "switch_events": pd.DataFrame(measures),
        "switch_video": pd.DataFrame(frames),
    }


def attribution(values, event):
    """Improvement for a decrease. Partition by averaging both intervention orders."""
    if event not in (0, 1, 2):
        raise ValueError("No cue in that interval")
    q = 1 << event
    p = q - 1
    base, earlier, now, both = (values[k] for k in (0, p, q, p | q))
    current = (base - now + earlier - both) / 2
    history = (base - earlier + now - both) / 2
    return current, history, [values[k] - values[k | q] for k in range(q)]


def effects(events, transfer=True):
    x = events[~events.key.isin(PORTRAITS)] if transfer else events
    out, arms = [], []
    for group, part in x[x.event >= 0].groupby(["job", "panel", "event"]):
        job, panel, i = group
        labels = {"job": job, "panel": panel, "tick": AT[i]}
        sums = part.groupby("branch")[FIELDS].sum().T
        for k in ("long", "last", "active", "first"):
            v = sums.loc[k]
            a, b, trace = attribution(v, i)
            if a + b != v[0] - v[7]:
                raise ValueError("Future cue affects an earlier event")
            out.append(
                {
                    **labels,
                    "metric": k,
                    "base": v[0],
                    "treated": v[7],
                    "now": a,
                    "carry": b,
                }
            )
            for prior, effect in enumerate(trace):
                arms.append({**labels, "metric": k, "history": prior, "change": effect})
    return pd.DataFrame(out), pd.DataFrame(arms)


def check(load):
    events = load("switch_events")
    video = load("switch_video")
    levels = {"job": SOURCES, "key": PEOPLE, "branch": range(8)}
    cohort(events, **levels, panel=rr.PANELS, event=PARTS)
    cohort(video, **levels)
    if not (
        np.isfinite(events[FIELDS]).all().all()
        and events[FIELDS].ge(0).all().all()
        and (events[FIELDS] % 1 == 0).all().all()
        and events.long.le(events.above).all()
        and events.above.mod(40).eq(0).all()
        and events.long.mod(40).eq(0).all()
        and (events["first"] + events["last"]).le(events.active).all()
        and np.isfinite(video[["seam", "bytes"]]).all().all()
        and video.bytes.gt(0).all()
        and video.seam.ge(0).all()
    ):
        raise ValueError("Invalid event metrics")
    z = events.assign(
        past=events.branch.to_numpy() & (2 ** (events.event + 1) - 1).to_numpy()
    )
    if (
        z.groupby(["job", "panel", "key", "event", "past"])[FIELDS]
        .nunique()
        .max()
        .max()
        != 1
    ):
        raise ValueError("Future choice changed committed events")
    for job, name in BASE.items():
        ref = load(name + "_coded")
        original = load(name + "_motion").set_index(["key", "method"])
        for branch, mode in zip((0, 7), SIDE, strict=True):
            m = events[events.job.eq(job) & events.branch.eq(branch)]
            y = m.groupby(["key", "panel"])[FIELDS].sum()
            x = ref[ref.method.eq(mode) & ref.threshold.eq(LEVEL)].set_index(
                ["key", "panel"]
            )
            uv = video[video.job.eq(job) & video.branch.eq(branch)].set_index("key")
            prior = original.xs(mode, level="method").loc[uv.index]
            if not (
                np.array_equal(y, x.loc[y.index, FIELDS])
                and np.array_equal(uv.bytes, prior.bytes)
                and np.allclose(uv.seam, prior.seam, atol=1e-6, rtol=0)
            ):
                raise ValueError("Counterfactual does not reproduce coded control")
    return effects(events)


def schedules(events, video):
    """Exploratory necessary conditions, never a detector fitted to this recording.

    Every fixed subset of the three opportunities, held constant across
    portraits and seeds. Include measurements before the first trigger so
    pause-duration denominators agree with the full recording study.
    """
    outside = events[~events.key.isin(PORTRAITS)]
    s = outside.groupby(["job", "panel", "branch"])[FIELDS].sum()
    reference = s.groupby(level=["job", "panel"]).transform("first")
    if not reference.long.gt(0).all():
        raise ValueError("No sustained openings to compare")
    changes = s - reference
    changes["reduction"] = 1 - s.long / reference.long
    by_clip = video[~video.key.isin(PORTRAITS)].sort_values(GROUP).set_index(GROUP)
    seam = by_clip[["seam", "bytes"]]
    control = seam.groupby(level=["job", "key"]).transform("first")
    if not control.gt(0).all().all():
        raise ValueError("Invalid baseline for continuity")
    ratios = (seam / control).groupby(level=["job", "branch"]).median()
    per_seed = changes.join(ratios)
    out = per_seed.groupby(level="branch").agg(
        worst_reduction=("reduction", "min"),
        largest_miss_increase=("active", "max"),
        max_seam_ratio=("seam", "max"),
        max_byte_ratio=("bytes", "max"),
        tracking_loss=("lost", "max"),
    )
    out["ending_per_view"] = (
        changes.groupby(level=["panel", "branch"])["last"]
        .sum()
        .groupby(level="branch")
        .max()
    )
    out["necessary"] = (
        out.worst_reduction.ge(0.25)
        & out.largest_miss_increase.le(0)
        & out.ending_per_view.le(0)
        & out.max_seam_ratio.le(1.05)
        & out.max_byte_ratio.le(1.05)
        & out.tracking_loss.le(0)
    )
    return per_seed, out
