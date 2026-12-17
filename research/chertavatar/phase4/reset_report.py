"""Same-frame test of the display jump at the encoder reset."""

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.grid import subjects
from phase3.records.common import SUBJECTS, cohort, finished
from phase3.score_iqa import SHA

from .keyframe import CONFIGS, choose


def export(root):
    a, b = (finished(root, j) for j in ("reset", "resettest"))
    c, t = (
        pd.DataFrame(rows(root / j, "light.jsonl", "rows"))
        for j in ("reset", "resettest")
    )
    if not (
        a["choice"] == b["choice"] == choose(c.to_dict("records"))
        and a["crf"] == b["crf"] == 22
        and a["codec"] == b["codec"] == finished(root, "brightness")["codec"]
        and b["weights"] == SHA
        and a["weights"] is None
    ):
        raise ValueError("Selection or encoding rule changed after calibration")
    return {"reset_design": c, "reset_check": t}


def verify(c, t, light):
    chosen = choose(c.to_dict("records"))
    test = list(dict.fromkeys(["base", "shift", "long", chosen]))
    cohort(c, key=subjects([1]), shift=[0, 8, 16, 24], method=CONFIGS)
    cohort(
        t[t.key.str.contains("-")],
        key=subjects([2, 3, 4]),
        shift=[0, 8, 16, 24],
        method=test,
    )
    cohort(t[~t.key.str.contains("-")], key=SUBJECTS, shift=[0], method=test)
    old = light[
        light.panel.eq("all") & light["mode"].eq("avc") & light.method.eq("bounded")
    ]
    matched = t[t.method.eq("base")].merge(
        old, on=["key", "shift"], how="outer", validate="1:1", suffixes=("", "_past")
    )
    if not (
        len(matched) == 32
        and matched.bytes.eq(matched.bytes_past).all()
        and np.allclose(matched.all_step, matched.step, atol=1.0e-6)
        and np.allclose(matched.all_excess, matched.excess, atol=1.0e-6)
        and np.allclose(matched.all_base, matched.seam, atol=1.0e-6)
        and t.independent.all()
    ):
        raise ValueError("Coded sizes, control frames or independent starts changed")
    for item in (c, t):
        if not (
            item.groupby(["key", "shift"])[["frames", "ticks"]]
            .nunique()
            .eq(1)
            .all()
            .all()
            and item.ticks.between(
                item.frames * 24 / 25 - 1, item.frames * 24 / 25 + 1
            ).all()
            and np.isfinite(item.select_dtypes("number")).all().all()
            and item.select_dtypes("number").ge(0).all().all()
        ):
            raise ValueError("Invalid display trial")
    return chosen


def effects(t, region):
    p = t.set_index(["method", "key", "shift"]).sort_index()
    ordinary = p.loc["base"]
    later = p.loc["shift"]
    # At a fixed transition subtract the perturbation when it was NOT
    # a start. At every virtual cut thus evaluate both potential streams.
    a = ordinary[region + "_base"] - later[region + "_base"]
    b = later[region + "_shift"] - ordinary[region + "_shift"]
    return {
        "panel": region,
        "n": len(a),
        "forward": a.median(),
        "wins": int((a > 0).sum()),
        "reverse": b.median(),
        "other": int((b > 0).sum()),
        "either": ((a + b) / 2).median(),
    }


def evaluate(c, t, light):
    selected = verify(c, t, light)
    contrasts = []
    stats = []
    for label, q in (
        ("calibration", c),
        ("speech", t[t.key.str.contains("-")]),
        ("portrait", t[~t.key.str.contains("-")]),
    ):
        for area in ("all", "center", "wall"):
            contrasts.append({"name": label, **effects(q, area)})
        for m, y in q.groupby("method"):
            base = q[q.method.eq("base")].set_index(["key", "shift"])
            v = y.set_index(["key", "shift"]).loc[base.index]
            a = {
                "name": label,
                "method": m,
                "n": len(v),
                "bytes": v.bytes.sum() / base.bytes.sum(),
                "flicker": v.all_step.median(),
                "residual": v.all_excess.median(),
                "seam": v.all_seam.mean(),
                "jump": v.all_peak.median(),
                "center": v.center_step.median(),
                "wall": v.wall.median(),
                "motion": v.motion.median(),
                "detail": v.detail.median(),
                "loss": v.temporal.median(),
            }
            if "quality640" in v:
                delta = v.quality640 - base.quality640
                a.update(quality=delta.median(), wins=(delta > 0).sum())
            stats.append(a)
    return selected, pd.DataFrame(contrasts), pd.DataFrame(stats)
