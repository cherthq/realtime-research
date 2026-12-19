"""Summarize post-hoc chromatic measurements with known missing-time limits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .checks import require
from .design import TRANSFER
from .horizon import count
from .intervals import write


def combine(d):
    key = ["trial", "arm", "key", "band", "area", "pp", "period"]
    require(
        not d.duplicated(key).any() and set(d.trial) == {"long", "mix"},
        "Duplicate or missing set",
    )
    for label, case in d.groupby("trial"):
        a = "wcd" if label == "long" else "cx"
        require(
            set(case.arm) == set(a)
            and set(case.key) == set(TRANSFER)
            and set(case.band) == {"green", "red", "blue"}
            and set(case.period) == {"early", "later", "end"}
            and set(case.area) == {"all", "central"}
            and set(case.pp) == {0.25, 0.5, 1.0}
            and len(case) == len(a) * 8 * 3 * 3 * 2 * 3,
            "Missing arm or threshold",
        )
        valid = np.arange(802, 32 * count(1800 if label == "long" else 900), 8)
        valid = valid[(valid + 89) % 25 != 24]
        require(
            case["at"].isin(valid).all()
            and case.hits.between(0, case.n).all()
            and np.allclose(case.fraction, case.hits / case.n, atol=1e-6)
            and (
                (case.peak - case.start > 0.01 * case.pp + 1e-9) | (case.hits == 0)
            ).all(),
            "Invalid peak event",
        )
        slots = {
            "later": len(valid),
            "early": sum(valid < 8300),
            "end": sum(valid >= valid[-1] + 1 - 7500),
        }
        require(case.n.eq(case.period.map(slots)).all(), "Missing timeline")
    for key, s in d.groupby(["trial", "arm", "band", "area", "period", "pp"]):
        yield dict(
            zip(["trial", "arm", "band", "area", "period", "pp"], key, strict=True),
            scans=int(s.n.sum()),
            hits=int(s.hits.sum()),
            cases=int(s.hits.gt(0).sum()),
            most=int(s.hits.max()),
            max_area=float(s.peak.max()),
            fraction=float(s.hits.sum() / s.n.sum()),
        )


def review(d, folder):
    """Keep only fixed subject identifiers and integers in the embedded timings."""
    lookup = {}
    full = d[
        (d.band == "green") & (d.area == "all") & (d.pp == 0.5) & (d.period == "later")
    ]
    for name, arms in [("long", "wcd"), ("mix", "cx")]:
        ticks = full[full.trial == name].pivot(index="key", columns="arm", values="at")
        lookup[name] = {}
        for who in TRANSFER:
            path = folder / ("chroma" + name) / (who + ".jpg")
            target = folder / ("motion_" + name) / (who[-2:] + ".mp4")
            require(
                path.is_file() and target.is_file(), f"Stage {path} and {target} first"
            )
            lookup[name][who[-2:]] = [int(ticks.at[who, k]) for k in arms]
    page = Path(__file__).with_name("motion_review.html").read_text(encoding="utf-8")
    marker = "/*PEAKS*/{}"
    require(page.count(marker) == 1, "Missing timing marker")
    final = page.replace(marker, json.dumps(lookup))
    dest = folder / "motion.html"
    if dest.exists():
        require(
            dest.read_text(encoding="utf-8") in (final, page),
            "Unexpected private viewer",
        )
    if not dest.exists() or dest.read_text(encoding="utf-8") != final:
        dest.write_text(final, encoding="utf-8", newline="\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--review",
        type=Path,
        help="Existing folder of private clips and contact sheets",
    )
    a = p.parse_args()
    d = pd.concat(
        pd.read_csv(a.root / ("chroma" + t) / "areas.csv") for t in ("long", "mix")
    )
    s = pd.DataFrame(list(combine(d)))
    # Keep exact fractions because the grid and the ceiling are both small.
    for name, data in [("areas", d), ("costs", s)]:
        dest = a.out / ("chroma_" + name + ".csv")
        if dest.exists():
            pd.testing.assert_frame_equal(
                pd.read_csv(dest),
                data.reset_index(drop=True),
                check_dtype=False,
                rtol=1e-10,
                atol=1e-12,
            )
        else:
            write(dest, data.to_dict("records"))
    q = s[(s.pp == 0.5) & s.area.eq("all") & s.period.eq("later")]
    if a.review:
        review(d, a.review)
    print(q.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
