"""Individual paired clocks for the 640 by 480 decision."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import tables
from .checks import require
from .followup import verify_states
from .overlap_report import STAGES, residual

RGB_SIZE = 32 * 480 * 640 * 3
DEVELOPMENT = ("postpacked1", "shaped640", "rgb640")
TRANSFER = ("biggerref", "biggertest")


def timing(root, jobs):
    for job in jobs:
        large = job in TRANSFER
        control = job == "biggerref"
        ref = "biggerref" if large else "grid640"
        match = verify_states(root, ref + ":fast", job + ":fast")
        info = json.loads((root / job / "complete.json").read_text())
        cfg = json.loads((root / job / "protocol.json").read_text())
        n = 192 if large else 24
        require(
            match["n"] == n
            and cfg["steps"] == 4
            and cfg["mixed"] == large
            and cfg["serial"]
            and cfg["trim"]
            and cfg["defer"]
            and cfg["height"] == 480
            and cfg["width"] == 640
            and cfg["look"] == 7
            and cfg["cool"] == (0.98 if large else 1.14)
            and cfg["open_rest"] == 5
            and cfg["modes"] == "fast"
            and (control or cfg["host_cues"] == "overlap1" and cfg["packed"])
            and bool(cfg.get("warm_extents"))
            == (job not in ("postpacked1", "biggerref"))
            and bool(cfg.get("stage_rgb")) == (job in ("rgb640", "biggertest")),
            "Mismatched service setup",
        )
        stats = info["stats"]
        actual = tables.lines(root / job / "blocks.jsonl")
        layout = {"ms": 0, "verified": [{"verified": 0}]}
        if cfg.get("warm_extents"):
            layout = json.loads((root / job / "layouts.json").read_text())
            require(
                layout["verified"][-1]["verified"] == layout["verified"][-1]["shapes"],
                "New layout",
            )
        yield dict(
            job=job,
            ref=ref,
            blocks=n,
            state=match["state"],
            rgb=match["rgb"],
            layouts=layout["verified"][-1]["verified"],
            startup_ms=layout["ms"],
            stage_bytes=stats.get("rgb_bytes", 0),
            stage_ms=stats.get("rgb_setup_ms", 0),
            reads=sum(stats.get("rgb_count", [])),
            moved=stats.get("rgb_transferred", 0),
            late=sum((r["front"] > 640) + (r["back"] > 640) for r in actual),
            p95=np.quantile([r["front"] for r in actual], 0.95),
            read_max=max(r["front_stages"]["readback_and_history"] for r in actual),
            worst=max(max(r["front"], r["back"]) for r in actual),
        )


def packets(root, jobs):
    for job in jobs:
        for r in tables.lines(root / job / "blocks.jsonl"):
            yield dict(
                job=job,
                portrait=r["portrait"],
                i=r["i"],
                ms=r["ms"],
                front=r["front"],
                back=r["back"],
                other=residual(r),
                **r["front_stages"],
            )


def decision(cases, rows, transfer=True):
    jobs = set(DEVELOPMENT + (TRANSFER if transfer else ()))
    require(
        set(cases.job) == set(rows.job) == jobs and cases.job.is_unique,
        "Missing resolution trial",
    )
    for trial in cases.itertuples():
        j = trial.job
        t = rows[rows.job == j]
        n = 192 if j in TRANSFER else 24
        require(
            t.portrait.nunique() == (8 if n == 192 else 2)
            and len(t) == trial.blocks == n
            and all(
                sorted(s.i) == list(range(24 if n == 192 else 12))
                for _, s in t.groupby("portrait")
            )
            and t.front.gt(0).all()
            and t.back.gt(0).all()
            and trial.late == int((t.front > 640).sum() + (t.back > 640).sum())
            and 0 <= trial.rgb <= n
            and 0 <= trial.state <= n,
            "Corrupted trial",
        )
        np.testing.assert_allclose(t.ms, t.front + t.back, atol=0.002)
        np.testing.assert_allclose(
            t.front, t[["other", *STAGES]].sum(axis=1, skipna=False), atol=0.002
        )
        np.testing.assert_allclose(
            [trial.read_max, trial.worst, trial.p95],
            [
                t.readback_and_history.max(),
                t[["front", "back"]].max().max(),
                t.front.quantile(0.95),
            ],
            atol=0.002,
        )
        if j in ("rgb640", "biggertest"):
            require(
                trial.reads == 2 * (n + 3)
                and trial.stage_bytes == RGB_SIZE
                and trial.moved == RGB_SIZE * trial.reads
                and trial.stage_ms > 0,
                "RGB transfer",
            )
        else:
            require(
                trial.reads == trial.stage_bytes == trial.moved == 0,
                "Unexpected staging",
            )
        if j in ("rgb640", "shaped640", "biggertest"):
            require(trial.layouts == 55 and trial.startup_ms > 0, "Unwarmed layout")
    dev = cases.set_index("job")
    out = {}
    for name in ["rgb640"] + (["biggertest"] if transfer else []):
        p = dev.loc[name]
        out[name] = bool(p.late == 0 and p.blocks == p.rgb == p.state)
    out["rgb640"] = bool(
        out["rgb640"] and dev.loc["rgb640"].read_max < dev.loc["shaped640"].read_max
    )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    jobs = DEVELOPMENT + (() if a.pilot else TRANSFER)
    c = pd.DataFrame(timing(a.root, jobs))
    t = pd.DataFrame(packets(a.root, jobs))
    print(decision(c, t, not a.pilot))
    for name, table in (("buffer_setup", c), ("buffer_clock", t)):
        tables.save(a.out / (name + ".csv"), table)
    print(c.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
