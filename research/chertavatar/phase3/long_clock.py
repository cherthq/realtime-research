"""Clock and picture checks for the longer, fixed-rate single-stream replay."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows

from . import program as p

RUNS = {"steady": ("call02", 791333), "steady2": ("call07", 791334)}
PCM = "71cf3d4a3fa8c40ff86b2837755434c2cd758c498c7ae0ce1d1711655236f618"
FIELDS = ["start", "ms", "encode", "send", "decode", "ready", "allocated", "bytes"]


def clock(x):
    """Reject retimed playback, hidden gaps and resets to the thinning phase."""
    ticks = np.arange(0, p.FRAMES, p.WINDOW)
    visible = p.keep(0, p.FRAMES).reshape(-1, p.WINDOW).sum(1)
    if not (
        np.array_equal(x.tick, ticks)
        and np.array_equal(x.visible, visible)
        and np.array_equal(x.free_group, (ticks // p.WINDOW + 1) % p.SPAN == 0)
        and x.changed.between(0, p.WINDOW).all()
        and np.isfinite(x[FIELDS]).all().all()
        and x[FIELDS].ge(0).all().all()
        and x.ms.gt(0).all()
        and x.bytes.gt(0).all()
        and x.send.add(0.01).ge(x.start + x.ms + x.encode).all()
        and np.allclose(x.ready, x.send + x.decode, atol=1e-3, rtol=0)
        and x["mode"].isin(["quiet", "onset", "speaking"]).all()
    ):
        raise ValueError("Missing or inconsistent clock entries")
    a = x.ms.to_numpy().reshape(-1, 2).sum(1)
    return {
        "key": x.key.iloc[0],
        "windows": len(x),
        "frames": int(x.visible.sum()),
        "late": int(x.ready.gt(640).sum()),
        "paired50": np.median(a),
        "paired95": np.quantile(a, 0.95),
        "ready50": x.ready.median(),
        "ready95": x.ready.quantile(0.95),
        "ready_max": x.ready.max(),
        "start95": x.start.quantile(0.95),
        "decode95": x.decode.quantile(0.95),
        "encode95": x.encode.quantile(0.95),
        "peak_gib": x.allocated.max() / 2**30,
        "mib": x.bytes.sum() / 2**20,
    }


def timeline(folder, who):
    return (
        pd.DataFrame(rows(folder, "clock.jsonl"))
        .rename(columns={"profile": "mode"})
        .assign(key=who)
    )


def metrics(root, job, who):
    folder = root / job
    shots = pd.DataFrame(rows(folder, "blocks.jsonl", "n"))
    if not (
        shots.portrait.eq(who).all()
        and set(shots.method) == set(p.ARMS)
        and set(shots.i) == set(range(p.BLOCKS))
        and not shots.duplicated(["i", "method"]).any()
        and shots.groupby("i")[["latent", "noise", "silence", "front", "back"]]
        .nunique()
        .eq(1)
        .all()
        .all()
        and shots.full_sha.notna().eq(shots.i.map(p.collect)).all()
    ):
        raise ValueError("Unpaired display treatments")
    tr = pd.DataFrame(rows(root / (job + "-sc"), "tracks.jsonl", "frames"))
    enc = pd.DataFrame(rows(root / (job + "-appearance"), "similarity.jsonl", "rows"))
    if not (
        len(tr) == p.FRAMES // 4 * len(p.ARMS)
        and tr.key.eq(who).all()
        and tr.j.between(0, 7).all()
        and tr.i.between(0, p.BLOCKS - 1).all()
        and not tr.duplicated(["i", "method", "j"]).any()
        and set(tr.method) == set(p.ARMS)
        and len(enc) == 2 * p.BLOCKS * len(p.ARMS)
        and enc.key.eq(who).all()
        and set(enc.method) == set(p.ARMS)
        and set(enc.i) == set(range(2 * p.BLOCKS))
        and not enc.duplicated(["i", "method"]).any()
        and enc.initial.between(-1.00001, 1.00001).all()
    ):
        raise ValueError("Unexpected picture sampling grid")
    quiet = shots.set_index(["i", "method"]).silence.rename("quiet")
    tr = tr.join(quiet, on=["i", "method"], validate="many_to_one")
    if not tr.quiet.eq(tr.silent).all():
        raise ValueError("Listening label changed")
    # Compare only frames that would be visible. Repeated speech and
    # deliberate cuts make these drift diagnostics, not lip-sync scores.
    t = tr.i * 32 + tr.j * 4
    tr = tr.loc[(t + 89) % 25 != 24].copy()
    tr["panel"] = panels(t.loc[tr.index])
    tr["face"] = tr.face_y.abs()
    tr["y"] = tr.light.abs()
    tr["opened"] = tr.gap.gt(0.08).where(tr.quiet & tr.gap.notna()).astype(float)
    tr["miss"] = tr.gap.isna()
    stats = tr.groupby(["key", "method", "panel"]).agg(
        n=("i", "size"),
        missing=("miss", "sum"),
        quiet=("opened", "count"),
        opened=("opened", "mean"),
        face=("face", "median"),
        face95=("face", lambda q: q.quantile(0.95)),
        frame=("y", "median"),
        head=("head", "median"),
        shoulder=("shoulder", "median"),
        corr=("corr", "median"),
        detail=("detail", "median"),
        iris=("iris_motion", "median"),
    )
    return stats, enc


def panels(ticks):
    return np.where(
        ticks < 1500, "start", np.where(ticks >= p.FRAMES - 1500, "end", "middle")
    )


def tables(root):
    shades = pd.DataFrame(rows(root / "steadypair", "paired.jsonl", "rows"))
    if len(shades) != 2 * p.BLOCKS * len(p.ARMS) * len(RUNS):
        raise ValueError("Color coverage changed")
    frames = []
    clocks = []
    speeds = []
    for job, (who, seed) in RUNS.items():
        folder = root / job
        meta = json.loads((folder / "protocol.json").read_text())
        done = json.loads((folder / "complete.json").read_text())
        if not (
            meta["pcm"] == PCM
            and meta["portraits"] == [who]
            and meta["seed"] == seed
            and tuple(meta["arms"]) == p.ARMS
            and meta["blocks"] == p.BLOCKS
            and meta["reuse_history"] == "plain"
            and meta["swap_cues"]
            and meta["prepared_audio"] == "cached"
            and meta["pixels"]
            and meta["affine"]
            and done["thermal_us"] == {"HW": 0, "SW": 0}
            and done["n"] == 2 * p.BLOCKS
            and done["eager"] == 0
            and done["replays"] == 4 * (p.BLOCKS + 2)
            and done["cue_switches"] > 1
            and done["fast_continuations"] > 0
            and done["release"] is False
        ):
            raise ValueError("Unmatched ten-minute protocol")
        x = timeline(folder, who)
        clocks.append(x)
        rates = clock(x)
        speeds.append(
            dict(
                rates,
                prime_ms=done["prime_ms"],
                switches=done["cue_switches"],
                max_gib=done["peak"] / 2**30,
                wall=done["elapsed"],
            )
        )
        stats, enc = metrics(root, job, who)
        mix = enc.merge(
            shades.loc[shades.key == who],
            on=["key", "method", "i"],
            validate="one_to_one",
        )
        if (
            len(mix) != 4 * p.BLOCKS
            or not mix.visible.eq(((16 * mix.i + 89) % 25) != 24).all()
        ):
            raise ValueError("Unmatched face window")
        mix = mix.loc[mix.visible].copy()
        mix["panel"] = panels(mix.i * 16)
        key = ["key", "method", "panel"]
        color = mix.groupby(key).agg(
            sampled=("i", "size"),
            seen=("seen", "sum"),
            unchanged=("same", "sum"),
            initial=("initial", "median"),
            source=("source", "median"),
            tint=("chroma", "median"),
            local95=("tail", "median"),
            lateral=("asymmetry", "median"),
        )
        frames.append(
            stats.join(color, how="inner", validate="one_to_one").reset_index()
        )
    return {
        "ten_clock": pd.concat(clocks),
        "ten_speed": pd.DataFrame(speeds),
        "ten_picture": pd.concat(frames),
    }


def verify(load):
    streams = load("ten_clock")
    rates = load("ten_speed")
    views = load("ten_picture")
    who = {subject for subject, _ in RUNS.values()}
    if not (
        set(streams.key) == set(rates.key) == set(views.key) == who
        and len(rates) == len(who)
        and set(views.method) == set(p.ARMS)
        and set(views.panel) == {"start", "middle", "end"}
        and len(views) == len(who) * len(p.ARMS) * 3
        and not views.duplicated(["key", "method", "panel"]).any()
        and views.missing.between(0, views.n).all()
        and views.seen.between(0, views.sampled).all()
        and views.unchanged.between(0, views.sampled).all()
    ):
        raise ValueError("Incomplete steady-state results")
    for subject in who:
        data = clock(streams[streams.key == subject])
        rate = rates.set_index("key").loc[subject]
        for k, v in data.items():
            if k != "key" and not np.isclose(v, rate[k], rtol=1e-5, atol=0.001):
                raise ValueError("Clock summary disagrees with packet rows")
