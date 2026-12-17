"""Check per-row perturbations without exporting any waveform or features."""

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort, finished


def export(root):
    done = finished(root, "context")
    if (
        done["device"] != "cpu"
        or done["base_sha"]
        != "08dea67ed3d35a75da49b056ce2ca59a0e9ce538b429143fb9022c9bd5c3b145"
    ):
        raise ValueError("Unexpected context encoder")
    m = pd.DataFrame(rows(root / "context", "influence.jsonl", "ticks"))
    t = pd.DataFrame(rows(root / "context", "context.jsonl", "rows"))
    values = pd.DataFrame(
        m.pop("energy").tolist(), columns=[f"z{i}" for i in range(32)]
    )
    scope = ["recording", "shift", "relative", "start", "look", "align"]
    d = t[scope].copy()
    for k in ("err", "signal"):
        X = np.stack(t[k])
        if X.shape != (480, 16):
            raise ValueError("Expected 16 conditioning vectors")
        d[k] = X.sum(axis=1)
    leaders = []
    for (l, a), group in t.groupby(["look", "align"]):
        for j, (err, sig) in enumerate(
            zip(np.stack(group.err).sum(0), np.stack(group.signal).sum(0), strict=True)
        ):
            leaders.append({"look": l, "align": a, "j": j, "error": err, "signal": sig})
    return {
        "influence": pd.concat([m, values], axis=1),
        "context": d,
        "vectors": pd.DataFrame(leaders),
    }


def check(m, d, v):
    cohort(m, tick=range(39))
    mat = m.set_index("tick").sort_index().to_numpy()
    if not (
        mat.shape == (39, 32)
        and np.isfinite(mat).all()
        and mat.min() >= 0
        and mat.sum(axis=1).min() > 0
    ):
        raise ValueError("Unexpected isolated signal strength")
    exp = {(7, 0), (3, 0), (0, 0), (3, 4), (0, 7)}
    fields = ["look", "align"]
    if set(d.groupby(fields).groups) != exp or set(v.groupby(fields).groups) != exp:
        raise ValueError("Different encoder conditions")
    for idx, z in d.groupby(fields):
        cohort(
            z,
            recording=[1, 2, 3, 4],
            shift=[0, 8, 16, 24],
            relative=[-32, 0, 32],
            start=[0, 16],
        )
        cohort(v.groupby(fields).get_group(idx), j=range(16))
    s = d.groupby(fields)[["err", "signal"]].sum()
    if not (
        all(np.isfinite(x.to_numpy()).all() for x in (v, d))
        and d[["err", "signal"]].min().min() >= 0
        and v[["error", "signal"]].min().min() >= 0
        and np.allclose(s, v.groupby(fields)[["error", "signal"]].sum())
        and s.signal.gt(0).all()
    ):
        raise ValueError("Mismatch between cells and vector summaries")
    s["relative_rms"] = np.sqrt(s.err / s.signal)
    s["first_changed"] = (
        v.assign(index=v.j.where(v.error > 0, 16)).groupby(fields)["index"].min()
    )
    print(
        "Tone peak row = tick minus six on interior ticks",
        (mat.argmax(1)[6:38] == np.arange(32)).sum(),
        "of 32",
    )
    print(
        "First-half perturbation share at future ticks 19 to 22",
        (mat[:, :16].sum(1) / mat.sum(1))[19:23].round(4),
    )
    return s
