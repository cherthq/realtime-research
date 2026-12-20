"""CPU-only upsample control and paired lag proxy at native 512.

The older 640 run retained summaries and hashes, not its raw landmark tracks.
Do not impute a 640 delay or use edge contrast as a perception metric.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import seed_report
from .follow_scale import EXTRA, records
from .follow_tracks import SEEDS, rows
from .size_repeat import LABEL


def panel(root, i):
    src = root / f"enlarged{i}"
    panels = json.loads((src / "complete.json").read_text())
    if panels != {"index": i, "source": f"narrow{i}", "blocks": 192}:
        raise ValueError("Mixed rendering trials")
    raw = rows(root / f"narrow{i}" / "blocks.jsonl")
    projected = rows(src / "scaled.jsonl")
    if len(raw) != 192 or len(projected) != 192:
        raise ValueError("Missing frames")
    compare = {(a["portrait"], a["i"]): a["sha"] for a in raw}
    rt = {(a["portrait"], a["i"]): a["from_rgb"] for a in projected}
    if compare != rt or len(rt) != 192:
        raise ValueError("Wrong 512 control")
    proxy = pd.read_csv(src / "proxy.csv")
    if (
        len(proxy) != 48
        or proxy.duplicated(["portrait", "arm", "mirror"]).any()
        or not proxy.mirror.isin([0, 1]).all()
    ):
        raise ValueError("Missing landmarks")
    proxy.loc[proxy.calibrated != 1, "lag_ms"] = np.nan
    proxy["abs_lag"] = proxy.lag_ms.abs()
    proxy["seed"] = SEEDS[i - 1]
    return proxy, records(src, LABEL, SEEDS[i - 1], "resampled")


def estimate(table, metrics, lhs, rhs, track, ratios):
    for col in metrics:
        values = table.pivot(index=["portrait", "seed"], columns="arm", values=col)
        x = values[[lhs, rhs]].set_axis(["base", "test"], axis=1)
        yield dict(
            control=lhs,
            test=rhs,
            track=track,
            metric=col,
            **seed_report.summarize(x, col in ratios),
        )


def compare(proxy, x):
    for mirror in [0, 1]:
        target = "mirror" if mirror else "face"
        a = proxy[proxy.mirror == mirror]
        b = x[(x.track == target) & (x.arm != "short640")]
        join = a.merge(b, on=["portrait", "arm", "seed"], validate="1:1")
        if len(join) != 96 or not np.allclose(
            join.reference_corr, join.av_corr, equal_nan=True, atol=1e-6
        ):
            raise ValueError("Envelope or source drift")
        for lhs, rhs in (("regular512", "short512"), ("short512", "resampled")):
            yield from estimate(
                a,
                ["lag_ms", "abs_lag", "peak", "lip_detail", "lip_contrast"],
                lhs,
                rhs,
                target,
                {"lip_detail", "lip_contrast"},
            )
        yield from estimate(b, seed_report.FACE, "short512", "resampled", target, set())
    for track in ("raw", "display"):
        y = x[x.track == track]
        metrics = (*seed_report.BODY, *EXTRA)
        for lhs, rhs in [("short512", "resampled"), ("resampled", "short640")]:
            yield from estimate(y, metrics, lhs, rhs, track, metrics)


def main():
    p = argparse.ArgumentParser()
    for k in ["archive", "root", "out"]:
        p.add_argument(k, type=Path)
    a = p.parse_args()
    extra, tracks = zip(*(panel(a.root, i) for i in range(1, 5)), strict=True)
    ref = pd.read_csv(a.out / "size_tracks.csv")
    w = pd.concat(tracks, ignore_index=True)
    proxy = pd.concat(extra, ignore_index=True)
    tests = pd.DataFrame(compare(proxy, pd.concat([ref, w], ignore_index=True)))
    for key, data in [
        ("display_tracks", w),
        ("display_proxy", proxy),
        ("display_effects", tests),
    ]:
        data.to_csv(a.out / (key + ".csv"), index=False, float_format="%.8g")
    view = tests.query(
        "track=='display' and metric in ['net8','net32','net64'] or (control=='regular512' and track=='face')"
    )
    print(
        view[["control", "test", "metric", "pairs", "estimate", "low", "high"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
