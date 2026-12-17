"""Separate scheduled collection, neighboring packets and the ordinary path."""

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort

from . import combined_report as cr
from .service import ARMS, TEST_SHIFT, TEST_TICK

JOB = "service768"
COND = ["method", "key", "shift"]
SITE = [*COND, "tick"]


def export(root):
    proof, d = cr.read(root, JOB)
    joins = pd.DataFrame(rows(root / JOB, "collections.jsonl"))
    prep = pd.DataFrame(rows(root / JOB, "preflight.jsonl"))
    return {
        "wide_check": proof,
        "wide_service": d,
        "wide_trace": joins,
        "wide_setup": prep,
    }


def check(load):
    proof, d, t, setup = (
        load("wide_" + name) for name in ("check", "service", "trace", "setup")
    )
    whole = cr.audit(proof, d, methods=ARMS, repeat=True)
    cohort(setup, key=proof.key.unique(), method=ARMS, shift=cr.HELD)
    if not (
        setup.automatic.all()
        and setup.objects.gt(0).eq(setup.method.eq(ARMS[1])).all()
        and (setup[["collect_ms", "freeze_ms", "objects"]] >= 0).all().all()
        and np.isfinite(setup[["collect_ms", "freeze_ms", "objects"]]).all().all()
        and not t.duplicated(SITE).any()
        and len(t) == len(d)
    ):
        raise ValueError("Incomplete preflight or packet cohort")
    a = d.merge(t, on=SITE, validate="1:1")
    marked = a["shift"].eq(TEST_SHIFT) & a.tick.eq(TEST_TICK)
    if not (
        len(a) == len(t)
        and a.injected.eq(marked).all()
        and a[marked].major.ge(1).all()
        and marked.sum() == 16
        and (a[["scans", "major", "scan_ms"]] >= 0).all().all()
        and a.scans.ge(a.major).all()
        and a.scan_ms.le(a.ms + 0.01).all()
        and a.scans.eq(0).eq(a.scan_ms.eq(0)).all()
    ):
        raise ValueError("Instrumentation not paired with the declared intervention")
    a["panel"] = np.select(
        [marked, a["shift"].eq(TEST_SHIFT)], ["forced", "neighbor"], default="ordinary"
    )
    groups = a.groupby(["method", "panel"])
    s = groups.agg(
        n=("ms", "size"),
        p50=("ms", "median"),
        p95=("ms", lambda a: a.quantile(0.95)),
        peak=("ms", "max"),
        late=("ms", lambda a: (a > 640).sum()),
        full=("major", "sum"),
        gc50=("scan_ms", "median"),
        gc_peak=("scan_ms", "max"),
        outside=("outside", "median"),
    )
    front = a[a.tick.mod(32).eq(0)].groupby(["method", "panel"]).ms.quantile(0.95)
    s["front95"] = front
    setup_cost = (setup.collect_ms + setup.freeze_ms).groupby(setup.method).median()
    ordinary = s.xs("ordinary", level="panel")
    ok = whole.at[ARMS[1], "late"] == 0 and all(
        ordinary.at[ARMS[1], x] <= 1.02 * ordinary.at[ARMS[0], x]
        for x in ("front95", "p95")
    )
    return s, setup_cost, bool(ok)
