"""Account for all half-block releases, audio reads and picture changes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .design import TRANSFER
from .checks import require
from .sink import count, read, schedule
from . import tables


def jobs(long=False):
    return {
        **{"sink" + k[-2:]: "mixc" + k[-2:] for k in TRANSFER},
        **({"sinklong": "longc04"} if long else {}),
    }


def collect(root, job, ref):
    src = root / job
    meta = read(src / "complete.json")
    cfg = read(src / "protocol.json")
    sender = pd.DataFrame(read(src / "clock.json"))
    recv = pd.DataFrame(read(src / "receipt.json")["packets"]).drop(columns="rgb")
    name, seed, seconds = schedule(ref)
    require(
        cfg["reference"] == ref
        and cfg["seed"] == seed
        and cfg["steps"] == 4
        and cfg["period_ms"] == 640
        and cfg["look"] == 7
        and cfg["portrait"] == name
        and cfg["seconds"] == seconds
        and cfg["blocks"] == meta["exact"] == meta["samples"] == count(seconds)
        and bool(meta["random_checked"]) == (seconds == 1800)
        and meta["consumed"]
        and sender.slot.equals(recv.slot),
        "Inconsistent timing run",
    )
    return pd.concat([sender, recv.drop(columns="slot")], axis=1).assign(
        job=job,
        exact=meta["exact"],
        consumed=meta["consumed"],
        rng=meta["random_checked"],
    )


def study(df, long=False, pilot=False):
    spec = {"sink01": "mixc01"} if pilot else jobs(long)
    require(
        set(df.job) == set(spec) and not df.duplicated(["job", "slot"]).any(),
        "Missing or duplicate timing job",
    )
    for job, ref in spec.items():
        _, _, duration = schedule(ref)
        t = df[df.job == job]
        n = count(duration)
        require(
            len(t) == 2 * n
            and np.array_equal(t.slot.to_numpy(), np.arange(2 * n))
            and t.consumed.eq(True).all()
            and t.exact.eq(n).all()
            and t.rng.eq(duration == 1800).all(),
            "Incomplete controls",
        )
        ints = t[["depth", "shown", "reads", "audio_late", "video_late"]].to_numpy()
        expected = (((np.arange(n * 32) + 89) % 25) != 24).reshape(-1, 16).sum(1)
        require(
            np.isfinite(t.select_dtypes("number").to_numpy()).all()
            and (ints >= 0).all()
            and (ints == np.floor(ints)).all()
            and t.depth.le(3).all()
            and t.reads.eq(64).all()
            and np.array_equal(t.shown, expected)
            and t.audio_late.le(t.reads).all()
            and t.video_late.le(t.shown).all()
            and t.audio_late.gt(0).equals(t.audio_max.ge(10))
            and t.video_late.gt(0).equals(t.video_max.ge(40))
            and t[["wake", "send", "audio_max", "video_max"]].ge(0).all().all()
            and t.compute.gt(0).all()
            and (t.receive + 1e-5 >= t.wake + t.compute).all()
            and (t.active.gt(0) & t.reserved.ge(t.active)).all(),
            "Invalid clock, receipt or display mask",
        )
        for side in [0, 1]:
            a = t.iloc[side::2]
            ready = a.compute + a.wake
            left = 640 - a.receive
            yield dict(
                job=job,
                side=("front", "back")[side],
                packets=n,
                median=ready.median(),
                p95=ready.quantile(0.95),
                slowest=ready.max(),
                ipc=(a.receive - ready).median(),
                receipt_p95=a.receive.quantile(0.95),
                margin=left.min(),
                readback_late=int((ready > 640).sum()),
                late=int((left < 0).sum()),
                queued=a.depth.max(),
                reads=a.reads.sum(),
                shown=a.shown.sum(),
                audio_late=a.audio_late.sum(),
                video_late=a.video_late.sum(),
                audio_max=a.audio_max.max(),
                video_max=a.video_max.max(),
                end_growth=(a.active.iloc[-1] - a.active.iloc[0]) / 2**20,
            )


def qualify(frame):
    return not frame[["late", "readback_late", "video_late"]].to_numpy().any()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    m = p.add_mutually_exclusive_group()
    m.add_argument("--pilot", action="store_true")
    m.add_argument("--long", action="store_true")
    args = p.parse_args()
    spec = {"sink01": "mixc01"} if args.pilot else jobs(args.long)
    t = pd.concat(
        [collect(args.root, j, r) for j, r in spec.items()], ignore_index=True
    )
    s = pd.DataFrame(study(t, args.long, args.pilot))
    print(
        s[["job", "side", "p95", "margin", "late", "audio_late", "video_late"]]
        .round(3)
        .to_string(index=False)
    )
    if not args.pilot:
        t.to_csv(
            args.out / "sink_packets.csv",
            index=False,
            lineterminator="\n",
            float_format="%.6f",
        )
        tables.save(args.out / "sink_service.csv", s)
    print("Frame and data schedule met", qualify(s))
    if not qualify(s):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
