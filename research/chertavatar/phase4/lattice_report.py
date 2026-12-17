"""Check held-out recovery and independently reconstruct all selector choices."""

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import finished

from .lattice import choose
from .receiver_report import restoration

ID = ["key", "shift", "mode", "crf"]
METRICS = ["psnr", "center", "structural", "detail_error", "time_error"]
TESTS = ("lattice", "lattice8")


def export(root):
    control = finished(root, "reconstruct")
    original = pd.DataFrame(
        rows(root / "reconstruct", "reconstruct.jsonl", "rows")
    ).rename(columns={"kernel": "mode"})
    tables = []
    for name in TESTS:
        done = finished(root, name)
        d = pd.DataFrame(rows(root / name, "samples.jsonl", "rows"))
        if (
            done["codec"] != control["codec"]
            or done["confirm"] != (name == "lattice8")
            or not d.signature.str.fullmatch(r"[a-f0-9]{64}").all()
            or not d.groupby(ID).signature.nunique().eq(1).all()
        ):
            raise ValueError("Mismatched streams")
        if name == "lattice":

            def record(df):
                return (
                    df[df.method.isin(["pillow", "lanczos", "rate"])]
                    .set_index(ID + ["method"])
                    .sort_index()[["signature", *METRICS]]
                )

            pd.testing.assert_frame_equal(record(original), record(d), check_exact=True)
        tables.append(d.drop(columns="signature").assign(job=name))
    return {"lattice": pd.concat(tables, ignore_index=True)}


def audit(data):
    if set(data.job) != set(TESTS):
        raise ValueError("Both reconstruction panels are required")
    tables = []
    for job, d in data.groupby("job"):
        confirm = job == "lattice8"
        table = restoration(d, phase=True, confirm=confirm)
        tags = ["nominal", "shifted", "observed", "offset_filter"]
        if (
            not d.groupby(ID)[tags].nunique().eq(1).all().all()
            or not np.isfinite(d[tags[:3]]).all().all()
            or not d[tags[:3]].abs().le(1).all().all()
            or not d.assign(person=d.key.str[-6:])
            .groupby(["person", "crf"])[tags[:2]]
            .nunique()
            .eq(1)
            .all()
            .all()
            or (confirm and not d.frames.eq(215).all())
        ):
            raise ValueError("Invalid selector calibration or sequence")
        modes = {k: g.set_index(ID).sort_index() for k, g in d.groupby("method")}
        b = modes["blind"]
        flags = np.array(
            [choose((r.nominal, r.shifted), r.observed) for r in b.itertuples()]
        )
        expected = np.where(
            flags[:, None], modes["boxPhase"][METRICS], modes["rate"][METRICS]
        )
        if not np.array_equal(flags, b.offset_filter) or not np.array_equal(
            expected, b[METRICS]
        ):
            raise ValueError("Readout differs from first-frame rule")
        grouping = ["mode", "crf"]
        k = (
            (modes["boxPhase"].psnr - modes["boxAligned"].psnr)
            .groupby(grouping)
            .median()
        )
        receipt = b.groupby(grouping).offset_filter.agg(["size", "sum"])
        receipt["phase_gain"] = k
        tables.append(
            table.assign(job=job).merge(
                receipt.reset_index(), on=grouping, validate="m:1"
            )
        )
    return pd.concat(tables, ignore_index=True)
