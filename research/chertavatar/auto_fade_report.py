"""One row per case and intervention. Keep lost landmarks out of the valid denominator."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from phase1 import read


def summarize(folder):
    raw = folder.parent / (folder.name + "-sc")
    assert json.loads((folder / "complete.json").read_text())["verified"] == 520
    assert json.loads((raw / "complete.json").read_text())["blocks"] == 720
    logs = pd.DataFrame(read(raw / "tracks.jsonl"))
    assert len(logs) == 720 and logs.passes.eq(1).all()
    values = []
    for (who, arm), g in logs.groupby(["who", "arm"]):
        assert list(g.i) == list(range(200, 260))
        control = logs[(logs.who == who) & (logs.arm == "control")]
        alarms = control.loc[control.alarm, "i"].to_list()
        alarm_ticks = g.loc[g.alarm, "i"].to_list()
        limit = min(alarms + alarm_ticks + [259])
        assert (
            g.loc[g.i <= limit, "digest"].to_list()
            == control.loc[control.i <= limit, "digest"].to_list()
        )
        q = g[g.i < 250]
        y = np.concatenate(q.luma.to_list())
        keep = (89 + np.arange(len(y))) % 25 != 24
        y = y[keep]
        gaps = np.array(q.gaps.to_list(), float).ravel()
        after = np.array(g[g.i >= 250].gaps.to_list(), float).ravel()
        values.append(
            {
                "portrait": who,
                "arm": arm,
                "alarms": int(g.alarm.sum()),
                "first": alarm_ticks[0] if alarm_ticks else None,
                "minimum": y.min(),
                "under32": int((y < 32).sum()),
                "under64": int((y < 64).sum()),
                "min_block": 200 + int(np.flatnonzero(keep)[y.argmin()] // 32),
                "opening": int((gaps > 0.08).sum()),
                "valid": int(np.isfinite(gaps).sum()),
                "resume": int((after > 0.08).sum()),
                "peak_change": np.abs(np.diff(y)).max(),
                "peak_seam": g.seam.max(),
                "peak_rgb": g.worst.max(),
                "p95": g.ms.quantile(0.95),
                "deadline": int((g.ms >= 1280).sum()),
            }
        )
    table = pd.DataFrame(values)
    table.to_csv(folder / "summary.csv", index=False)
    print(table.round(2).to_string(index=False))
    return table


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
