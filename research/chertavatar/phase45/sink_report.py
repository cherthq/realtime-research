"""Read delivered H.264, not VAE tensors, for the two receiver arms."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import receiver
from .tables import save


def check(r):
    evidence = r.wire_seams
    end = round(
        (r.marker_ms + r.delay_ms + r.cut_ms + r.cut_error_ms + r.mute_dispatch_ms) * 24
    )
    seen = [p for p in r.packets if p[0] + p[1] == evidence["position"]]
    if len(seen) != 1 or r.residual_peak != 0:
        raise ValueError("Cut not on a known edge or nonzero residual")
    start, length, speech, at, *_ = seen[0]
    heard = max(0, min(length * 1920, 2 * (end - at)))
    active = bool(
        length == 16 and speech and start % 32 == 9 and at <= end < at + length * 960
    )
    if (
        abs(heard - evidence["heard"]) > 2
        or active != evidence["eligible"]
        or evidence["armed"] != (r.mode == "recode7")
        or evidence["applied"]
        and (not active or not evidence["armed"])
        or (evidence["repair_ms"] > 0) != evidence["applied"]
    ):
        raise ValueError("Not the muted tail of a published second half")
    return dict(
        **evidence,
        start=start,
        first_half=int(start % 32 == 25),
        cut_packet=(end - at) / 24,
    )


def assess(t, video):
    both = {"base7", "recode7"}
    if (
        set(t["mode"]) != both
        or t.duplicated(["name", "phase", "mode"]).any()
        or not t.groupby(["name", "phase", "cut_ms"]).size().eq(2).all()
    ):
        raise ValueError("Incomplete arm pairing")
    if len(t) == 32:
        cuts = dict(zip(range(0, 32, 4), (120, 365, 385, 500, 622, 705, 863, 980)))
        if (
            set(t.name) != {"answer", "pulse"}
            or set(t.phase) != set(cuts)
            or (t.phase.map(cuts) != t.cut_ms).any()
        ):
            raise ValueError("Different final assignment")
    elif len(t) != 4:
        raise ValueError("Unexpected receiver count")
    clocks = pd.DataFrame(receiver.interrupted("receiver", t))
    flags = pd.DataFrame(check(r) for r in t.itertuples())
    x = pd.concat([clocks, flags], axis=1)
    keys = ["name", "phase", "mode", "cut_ms"]
    if (
        len(video) != len(t) * 8
        or video.duplicated(keys + ["window", "mirror"]).any()
        or set(video.window) != {"idle", "stale", "prior", "hold"}
        or set(video.mirror) != {0, 1}
    ):
        raise ValueError("Lost decoded readings")
    joined = video.merge(t[keys + ["idle_ms"]], on=keys, validate="many_to_one")
    if len(joined) != len(video) or not np.allclose(joined.idle_ms_x, joined.idle_ms_y):
        raise ValueError("Stale reader")
    for window in ("idle", "stale", "prior"):
        group = video[video.window == window].pivot(
            index=keys, columns="mirror", values="excursion"
        )
        x[window + "_motion"] = (
            group.min(axis=1, skipna=False)
            .reindex(pd.MultiIndex.from_frame(t[keys]))
            .to_numpy()
        )
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("job")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    src = a.root / a.job
    value = json.loads((src / "complete.json").read_text())
    reader = a.root / ("read" + a.job)
    meta = json.loads((reader / "complete.json").read_text())
    tr = pd.DataFrame(
        json.loads(s) for s in (src / "playback.jsonl").read_text().splitlines()
    )
    if value != {"turns": len(tr), "phone": False, "release": False} or meta != {
        "source": a.job,
        "cuts": len(tr),
        "tracks": 8 * len(tr),
    }:
        raise ValueError("Wrong receiver or study")
    video = pd.read_csv(reader / "excursion.csv")
    x = assess(tr, video)
    if len(x) == 32:
        save(a.out / "sink_repairs.csv", x)
        save(a.out / "sink_vision.csv", video)
    for arm, z in x.groupby("arm"):
        print(
            arm,
            "assigned",
            len(z),
            "eligible",
            z.eligible.sum(),
            "applied",
            z.applied.sum(),
            "median applied ms",
            z.loc[z.applied, "repair_ms"].median(),
            "idle ms",
            z.idle_ms.median(),
            "worst residual",
            z.residual.max(),
        )
    g = x.pivot(
        index=["trace", "phase"],
        columns="arm",
        values=["position", "idle_ms", "applied", "idle_motion"],
    )
    ok = g.position.base7.eq(g.position.recode7) & g.applied.recode7.astype(bool)
    print("Same boundary and applied", int(ok.sum()))
    if ok.any():
        print(g["idle_motion"][ok].sum())
        print(
            "Matched idle time delta",
            np.median(g.idle_ms.recode7[ok] - g.idle_ms.base7[ok]),
        )


if __name__ == "__main__":
    main()
