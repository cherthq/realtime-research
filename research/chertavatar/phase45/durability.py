"""Paired half-hour effects. Each row describes a trajectory or a set of trajectories.

Only complete, corresponding 32 s periods contribute face statistics. Inferences
are paired by portrait. The two discovery jobs share a portrait and a seed.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import checks
from .posture import LAGS
from .tables import save
from .validation import COHORT, light

PERIOD = 800
N = 56


def periods(a, b):
    """Both arms clear of a severe drop throughout the entire period."""
    a, b = (np.asarray(x, dtype=float) for x in (a, b))
    if a.shape != b.shape or a.shape != (45024,) or not np.isfinite(a + b).all():
        raise ValueError("Missing ticks")
    low = np.median(a[:PERIOD]) / 2
    return (np.minimum(a, b)[: N * PERIOD].reshape(N, PERIOD) >= low).all(axis=1)


def relevant(cycles, a, b, healthy):
    def select(tag):
        v = cycles[cycles.job == tag].set_index("cycle").sort_index()
        if list(v.index) != list(range(N)) or (v.frames != 100).any():
            raise ValueError("Incomplete sample")
        return v

    x, y = map(select, [a, b])
    if not x.key.equals(y.key):
        raise ValueError("Portrait mismatch")
    # Difference of the medians in each cycle, then a median across matched cycles.
    good = healthy & (np.minimum(x.face, y.face) > 0)
    metrics = [
        "photo",
        "warm",
        "luma",
        "detail",
        "left",
        "right",
        "gape",
        "yaw",
        "iris",
    ]
    delta = y.loc[good, metrics] - x.loc[good, metrics]
    if not len(delta):
        raise ValueError("No comparable periods")
    return {
        "lit_periods": int(sum(healthy)),
        "face_periods": int(good.sum()),
        "failed_tracks_a": int((100 - x.face).sum()),
        "failed_tracks_b": int((100 - y.face).sum()),
        **{"delta_" + k: v for k, v in delta.median().items()},
    }


def effects(root, directory, *, complete=True):
    checks.duration(directory, transfer=complete)
    panel = pd.read_csv(directory / "guard.csv")
    panel = panel[panel.group != "discovery"].set_index("job")
    cycles = pd.read_csv(directory / "cycles.csv")
    motion = pd.read_csv(directory / "lit_motion.csv")
    expected = set(COHORT)
    got = set()
    for name, x in panel.loc[panel.index == panel.base].iterrows():
        y = panel.loc[x.guarded]
        item = (x.key, x.seed, x.group)
        if item in got or item not in expected or item != (y.key, y.seed, y.group):
            raise ValueError("Unexpected portrait or seed")
        got.add(item)
        ok = periods(light(root, name), light(root, x.guarded))
        v = motion[(motion.base == name) & (motion.arm == x.guarded)].set_index("lag")
        if sorted(v.index) != sorted(LAGS) or not np.isfinite(v.ratio).all():
            raise ValueError("Missing motion lag")
        row = {
            "key": x.key,
            "seed": x.seed,
            "group": x.group,
            "actions": int(y.blocks_with_action),
            "blocks": int(y.n),
            "identical_blocks": int(y.untouched),
            "dark_a": x.dark_ticks / 25,
            "dark_b": y.dark_ticks / 25,
            "black_a": x.black_ticks / 25,
            "black_b": y.black_ticks / 25,
            "dark_saved": (x.dark_ticks - y.dark_ticks) / 25,
            "jumps_saved": int(x.jump_ticks - y.jump_ticks),
            "more_frozen": int(y.frozen - x.frozen),
            "more_black_events": int(y.black_events - x.black_events),
            "more_late": int(y.packet_late - x.packet_late),
            "in_range": bool(v.ratio.between(0.95, 1.15).all()),
            **{"movement_" + str(t): v.loc[t, "ratio"] for t in LAGS},
            **relevant(cycles, name, x.guarded, ok),
        }
        yield row
    if complete and got != expected:
        raise ValueError("Missing paired rollout")


def breakdown(rows):
    # The transfer group includes both the shared and new rows. Do not add the groups.
    for group in ("dev", "shared", "new", "transfer"):
        t = (
            rows[rows.group != "dev"]
            if group == "transfer"
            else rows[rows.group == group]
        )
        if not len(t):
            continue
        yield {
            "group": group,
            "n": len(t),
            "seeds": int(t.seed.nunique()),
            "action_fraction": t.actions.sum() / t.blocks.sum(),
            "affected": int((t.dark_a > 0).sum()),
            "better": int((t.dark_saved > 0).sum()),
            "worse": int((t.dark_saved < 0).sum()),
            "new_dark": int(((t.dark_a == 0) & (t.dark_b > 0)).sum()),
            "new_black": int(((t.black_a == 0) & (t.black_b > 0)).sum()),
            **{
                k: t[k].sum()
                for k in ["dark_a", "dark_b", "black_a", "black_b", "jumps_saved"]
            },
            "min_saved_excluding_one": t.dark_saved.sum() - t.dark_saved.max()
            if len(t) > 1
            else np.nan,
            "more_jumps": int((t.jumps_saved < 0).sum()),
            **{
                k: int((t[k] > 0).sum())
                for k in ["more_frozen", "more_black_events", "more_late"]
            },
            "in_range": int(t.in_range.sum()),
            **{
                "median_" + str(tick): t["movement_" + str(tick)].median()
                for tick in LAGS
            },
        }


def follow_through(root, rows, moves):
    """A descriptive follow-up for rare updates on otherwise lit trajectories.

    An observation starts at the correction, ends just before the next one
    and uses only tracks with both endpoints strictly within its window.
    """
    from .longitudinal import arms
    from .tables import lines

    for row in rows.itertuples():
        if row.dark_a or row.dark_b or not 1 <= row.actions <= 10:
            continue
        name = row.key[-2:]
        ref = "longc" + name
        trial = "longx" + name + ("r" if name == "01" else "")
        t = arms(root, ["movev" + name])
        starts = [
            i
            for i, v in enumerate(lines(root / trial / "blocks.jsonl"))
            if v["actions"]
        ]
        if len(starts) != row.actions:
            raise ValueError("Intervention count mismatch")
        a, b = t[ref], t[trial]
        for i, j in zip([0, *starts], [*starts, row.blocks], strict=True):
            if j - i < 4:
                continue
            for lag in LAGS:
                m = a.xs(lag, level="lag").px
                n = b.xs(lag, level="lag").px
                ok = (
                    (m.index >= 32 * i)
                    & (m.index + lag < 32 * j)
                    & m.notna()
                    & n.notna()
                )
                if not ok.any():
                    continue
                moves.append(
                    dict(
                        key=row.key,
                        first=i,
                        end=j,
                        lag=lag,
                        n=int(ok.sum()),
                        ratio=n[ok].median() / max(1e-6, m[ok].median()),
                    )
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("proof", type=Path)
    args = parser.parse_args()
    detail = pd.DataFrame(effects(args.root, args.proof))
    summary = pd.DataFrame(breakdown(detail))
    subset = []
    follow_through(args.root, detail, subset)
    if subset:
        save(args.proof / "rare_updates.csv", subset)
    save(args.proof / "durability.csv", detail)
    save(args.proof / "cohorts.csv", summary)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
