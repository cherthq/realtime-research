"""Check the composition and denominators of the extended Phase 4.5 comparisons."""

import numpy as np
import pandas as pd

from .checks import require


def reliability(d, totals, runs):
    """Reconcile 20 trajectories, including the inactive subjects."""
    require(
        len(d) == 10 and set(d.key) == {f"call{i:02d}" for i in range(1, 11)},
        "Need 10 unique portraits",
    )
    require(
        set(d[d.group == "dev"].key) == {"call02", "call07"},
        "Wrong development partition",
    )
    require(
        (d.blocks == 1407).all() and d.actions.between(0, d.blocks).all(),
        "Unbounded actions",
    )
    count = {"dev": 2, "shared": 4, "new": 4, "transfer": 8}
    require(
        len(totals) == len(count) and set(totals.group) == set(count), "Cohort missing"
    )
    slim = runs[runs.group != "discovery"]
    require(
        len(slim) == 20
        and slim.job.is_unique
        and slim.frames.eq(45024).all()
        and slim.split.eq(1).all(),
        "Incomplete split durations",
    )
    for dt in d.itertuples():
        r = slim[
            (slim.key == dt.key) & (slim.seed == dt.seed) & (slim.group == dt.group)
        ]
        require(
            len(r) == 2
            and r.base.nunique() == r.guarded.nunique() == 1
            and r.blocks_with_action.eq(dt.actions).all(),
            "Changed long condition",
        )
        for col, job in zip("ab", [r.base.iloc[0], r.guarded.iloc[0]]):
            arm = r.set_index("job").loc[job]
            for axis in ("dark", "black"):
                np.testing.assert_allclose(
                    arm[axis + "_ticks"] / 25, getattr(dt, axis + "_" + col), atol=1e-5
                )
    for row in totals.itertuples():
        z = d[d.group != "dev"] if row.group == "transfer" else d[d.group == row.group]
        require(
            row.n == len(z) == count[row.group] and z.seed.nunique() == row.seeds,
            "Wrong partition",
        )
        np.testing.assert_allclose(
            z.actions.sum() / z.blocks.sum(), row.action_fraction, atol=1e-6
        )
        require(
            (z.dark_a > 0).sum() == row.affected
            and (z.dark_a > z.dark_b).sum() == row.better
            and z.in_range.sum() == row.in_range,
            "Changed reliability count",
        )
        for col in ("dark_a", "dark_b", "black_a", "black_b", "jumps_saved"):
            np.testing.assert_allclose(z[col].sum(), getattr(row, col), atol=1e-5)
        for lag in (8, 32, 64):
            np.testing.assert_allclose(
                z[f"movement_{lag}"].median(), getattr(row, f"median_{lag}"), atol=2e-6
            )


def public_panel(data, events, silence, faces):
    """Independently count complete stimuli, control intervals and missing detections."""
    methods = {"whole", "split", "guard", "few"}
    require(
        len(data) == 80
        and set(data.method) == methods
        and set(data.key) == set(range(61, 81))
        and not data.duplicated(["method", "key"]).any(),
        "Missing or repeated public case",
    )
    for col in ("seed", "frames", "blocks", "clips", "ticks"):
        require(
            data.groupby("key")[col].nunique().eq(1).all() and data[col].notna().all(),
            "Public case mismatch",
        )
    require(
        (data.blocks == (data.frames + 31) // 32).all()
        and (
            data.packets == np.where(data.method == "whole", 1, 2) * data.blocks
        ).all(),
        "Invalid block or packet count",
    )
    require(
        (
            data.groupby("method")[["frames", "blocks", "clips"]].sum()
            == [52500, 1648, 80]
        )
        .all()
        .all(),
        "Changed public assignment",
    )
    for left, right in [
        ("black_ticks", "dark_ticks"),
        ("dark_ticks", "frames"),
        ("clear", "seen"),
        ("seen", "clips"),
        ("late", "packets"),
    ]:
        require(data[left].between(0, data[right]).all(), "Impossible public event")
    require(
        not events.duplicated(["method", "mirror", "key", "clip"]).any()
        and set(events.mirror) == {0, 1},
        "Duplicate event",
    )
    require(
        len(events) == 640
        and len(silence) == 8
        and not silence.duplicated(["method", "mirror"]).any(),
        "Missing controls",
    )
    require(
        events.usable.isin([0, 1]).all()
        and (events.loc[events.usable == 0, ["real", "silent"]].isna()).all().all()
        and events.loc[events.usable == 1, ["real", "silent"]].isin([0, 1]).all().all(),
        "Missing event is not a negative example",
    )
    for row in silence.itertuples():
        z = events[(events.method == row.method) & (events.mirror == row.mirror)]
        expect = data[data.method == row.method].set_index("key").clips
        require(
            len(z) == 80
            and z.groupby("key").size().sort_index().equals(expect.sort_index()),
            "Missing clips",
        )
        require(
            z.d.notna().sum() == row.assigned == 72
            and z.usable.sum() == row.tracked
            and z.real.sum() == row.real
            and z.silent.sum() == row.silent
            and z[z.usable == 1].key.nunique() == row.cases,
            "Unpaired silent comparison",
        )
    require(
        len(faces) == 60
        and not faces.duplicated(["key", "control", "test"]).any()
        and faces.groupby(["control", "test"]).key.nunique().eq(20).all(),
        "Incomplete regions",
    )
    require(
        faces.both.between(
            np.maximum(0, faces["first"] + faces.second - faces.frames),
            np.minimum(faces["first"], faces.second),
        ).all(),
        "Impossible face overlap",
    )
    require(
        (faces.retained == (faces.both >= 0.8 * faces.frames)).all(),
        "Changed face coverage",
    )
    for x in ("light", "pale", "hot", "spread"):
        np.testing.assert_allclose(
            faces[x + "_b"] - faces[x + "_a"],
            faces[x + "_diff"],
            atol=1.5e-4,
            equal_nan=True,
        )


def audit(root):
    def group(names):
        return (pd.read_csv(root / (file + ".csv")) for file in names.split())

    reliability(*group("durability cohorts guard"))
    public_panel(
        *group("external_cases external_speech_events external_silence external_face")
    )
    print("Checked 20 long runs, 80 public renders and 640 speech/control assignments")
