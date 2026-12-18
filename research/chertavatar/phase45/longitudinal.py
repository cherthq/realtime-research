"""Paired, same-clock summaries of long runs and replicated boundaries."""

import json

import numpy as np
import pandas as pd

from .factor import cells
from .horizon import count
from .posture import LAGS, pairs
from .tables import lines


def arms(raw, names, seconds=1800):
    marks = {
        (t, k)
        for t, _, edges in pairs((i, i) for i in range(2, count(seconds) * 32, 8))
        for k in edges
    }
    out = {}
    for job in names:
        src = raw / job
        expected = json.loads((src / "complete.json").read_text())
        for name, number in expected.items():
            t = pd.read_csv(src / (name + ".csv"))
            if (
                name in out
                or len(t) != number
                or set(t.run) != {name}
                or set(zip(t.t, t.lag, strict=True)) != marks
                or len(t) != len(marks)
                or (t.px.notna() != (t.points >= 6)).any()
                or ((t.power < 0) | (t.power > t.lag)).any()
            ):
                raise ValueError("Invalid sampled displacement")
            out[name] = t.set_index(["t", "lag"]).sort_index()
    return out


def pair_motion(traces, against):
    for left, right in against:
        a, b = traces[left], traces[right]
        if not a[["key", "power", "cycle"]].equals(b[["key", "power", "cycle"]]):
            raise ValueError("Different portraits or phase")
        for lag in LAGS:
            group = a.index.get_level_values("lag") == lag
            for label, y in {
                "all": np.ones(len(a), bool),
                "opening": a.cycle < 4,
                "end": a.cycle >= 50,
                "active": a.power * 2 >= lag,
                "silent": a.power == 0,
            }.items():
                m = group & y
                if not m.any():
                    continue
                x, z = a.loc[m, "px"], b.loc[m, "px"]
                valid = x.notna() & z.notna()
                if not valid.any():
                    raise ValueError("No matched trajectories")
                rec = {
                    "base": left,
                    "arm": right,
                    "key": a.key.iloc[0],
                    "label": label,
                    "lag": lag,
                    "possible": len(x),
                    "lost_base": x.isna().sum(),
                    "lost_arm": z.isna().sum(),
                    "paired": int(valid.sum()),
                    "a_px": x[valid].median(),
                    "b_px": z[valid].median(),
                    "a95_px": x[valid].quantile(0.95),
                    "b95_px": z[valid].quantile(0.95),
                    "delta_px": (z[valid] - x[valid]).median(),
                }
                yield {**rec, "ratio": rec["b_px"] / max(rec["a_px"], 1e-6)}


def ordinary(root, pairs):
    """Count actions vs reference and compare every block before divergence."""
    for base, arm in pairs:
        settings = [
            json.loads((root / name / "protocol.json").read_text())
            for name in [base, arm]
        ]
        fields = ("portrait", "seed", "steps", "style", "mode", "pcm", "blocks")
        baseline, variant = settings
        if any(baseline[k] != variant[k] for k in fields):
            raise ValueError("Unmatched long runs")
        original = lines(root / base / "blocks.jsonl")
        subject = lines(root / arm / "blocks.jsonl")
        crossed = False
        rows = []
        for i, (x, y) in enumerate(zip(original, subject, strict=True)):
            action = y["actions"]
            crossed |= action > 0
            if (not crossed and x["sha"] != y["sha"]) or i != x["i"] or i != y["i"]:
                raise ValueError("Unexpected deviation before intervention")
            rows.append((action, int(x["sha"] == y["sha"]), y["strength"], y["score"]))
        if len(rows) != baseline["blocks"]:
            raise ValueError("Incomplete study")
        a, eq, w, score = np.array(rows).T
        yield {
            "base": base,
            "guarded": arm,
            "method": variant["guard"],
            "n": len(a),
            "untouched": int(eq.sum()),
            "blocks_with_action": int(sum(a > 0)),
            "first": int((a > 0).argmax()) if a.any() else "",
            "acted": int(a.sum()),
            "total_strength": w.sum(),
            "peak_ratio": score.max(),
        }


def counterfactual(root, jobs):
    for job in jobs:
        f = root / job
        t = pd.read_csv(f / "factor.csv")
        meta = json.loads((f / "complete.json").read_text())
        q = meta["query"]
        axes = ["history", "noise", "audio"]
        expected = cells(q, meta["donors"], meta["replace"])
        if (
            len(t) != meta["rows"]
            or meta["cells"] != len(expected)
            or set(t.groupby(axes).groups) != set(expected)
            or (
                t.control != ((t.history == t.noise) & (t.audio == q)).astype(int)
            ).any()
            or not t.low.between(0, 32).all()
        ):
            raise ValueError("Missing interventions")
        for (h, r, s), b in t.groupby(axes):
            if sorted(b.block) != list(range(meta["count"])):
                raise ValueError("Incomplete replay")
            yield {
                "job": job,
                "history": h,
                "noise": r,
                "audio": s,
                "exact_control": b.control.min(),
                "min": b["min"].min(),
                "dark_ticks": b.low.sum(),
                "mean": b["mean"].mean(),
                "max_dc": b.dc_peak.max(),
            }
