"""Untuned, repeated four-voice challenge for the long exposure ablation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import intervals, long_face, longitudinal, tables, validation
from .checks import require
from .design import TRANSFER
from .horizon import count, sample
from .posture import LAGS

N = count(900)
TIMES = (7500, 15000, N * 32)
TICK = np.concatenate([32 * i + sample(i, N) for i in range(N)])
QUIET = (TICK % 800 >= 763) | (TICK % 800 < 29)


def pair(root, key):
    sa, sb = ("c" + key[-2:], "x" + key[-2:])
    names = ("mix" + sa, "mix" + sb)
    rng = []
    sounds = []
    opening = []
    seed = 384031 + int(key[-2:])
    for job, mode in zip(names, ("plain", "weak"), strict=True):
        src = root / job
        spec, meta, initial = (
            json.loads((src / (item + ".json")).read_text())
            for item in ("protocol", "complete", "initial")
        )
        require(
            spec["portrait"] == key
            and spec["mode"] == "fast"
            and spec["steps"] == 4
            and spec["mixture"]
            and spec["guard"] == mode
            and spec["seed"] == seed
            and spec["seconds"] == 900
            and spec["blocks"] == meta["samples"] == N
            and not spec["lowmem"]
            and not spec["style"]
            and not spec["boundaries"]
            and spec["record_rng"]
            and len(meta["recorded"]) == 64
            and meta["ticks"] == N * 32
            and meta["selected"] == len(TICK),
            "Changed trial configuration",
        )
        rng.append(meta["recorded"])
        sounds.append(spec["pcm"])
        opening.append(initial)
    require(
        rng[0] == rng[1] and opening[0] == opening[1] and sounds[0] == sounds[1],
        "Unmatched streams",
    )
    proof = next(longitudinal.ordinary(root, [names]))
    anchor = np.median(validation.light(root, names[0])[:800])
    data = []
    for job in names:
        records = tables.lines(root / job / "blocks.jsonl")
        x = validation.light(root, job)
        delta = np.asarray([s["move"] for s in records]).ravel()
        h = np.array([[s["front"], s["back"]] for s in records])
        require(
            x.shape == delta.shape == (N * 32,)
            and all(
                s["i"] == i
                and s["clock"] == (89 + 32 * (i + 1)) * 1920
                and s["phase"] == i % 25
                and s["portrait"] == key
                and s["method"] == "fast"
                for i, s in enumerate(records)
            )
            and h.shape == (N, 2)
            and np.isfinite(h).all()
            and (h > 0).all()
            and np.allclose(h.sum(axis=1), [s["ms"] for s in records])
            and np.isfinite(delta).all(),
            "Missing media or invalid timing",
        )
        for length in TIMES:
            n = (length + 15) // 16
            z = h.ravel()[:n]
            data.append(
                dict(
                    key=key,
                    job=job,
                    seed=seed,
                    ticks=length,
                    packets=n,
                    frozen=int((delta[1:length] == 0).sum()),
                    late=int(sum(z > 640)),
                    packet95=np.quantile(z, 0.95),
                    ms_max=z.max(),
                    edits=sum(
                        v.get("actions", 0) > 0 for v in records[: (length + 31) // 32]
                    ),
                    **validation.counts(x[:length], anchor),
                )
            )
    common = (
        np.minimum(*(validation.light(root, j) for j in names))[TICK] >= anchor * 0.5
    )
    faces = []
    for flip in (0, 1):
        arrays = []
        for job in names:
            f = (
                root
                / (("mixmirror" if flip else "mixdrift") + job[3:])
                / (job + ".csv")
            )
            v = pd.read_csv(f)
            require(
                set(v.job) == {job}
                and set(v.key) == {key}
                and np.array_equal(v.i * 32 + v.j, TICK),
                "Changed face clock",
            )
            arr = v[["left", "right", "gape"]].to_numpy(float)
            require(np.array_equal(np.isfinite(arr).all(1), v.ok), "Broken track")
            arrays.append(arr)
        for z in long_face.index(*arrays, common, TICK, QUIET):
            faces.append(dict(key=key, mirror=flip, **z))
    photos = []
    mask = (TICK % 8 == 2) & (TICK < 22400)
    for job in names:
        d = pd.read_csv(root / ("mixdrift" + job[3:]) / (job + ".csv"))
        for dim in ("photo", "detail"):
            v = d[dim].to_numpy()
            first = np.median(v[mask & (TICK < 3200)])
            last = np.median(v[mask & (TICK >= 19200)])
            photos.append(
                dict(
                    job=job,
                    key=key,
                    feature=dim,
                    first=first,
                    last=last,
                    drift=last - first,
                )
            )
    return data, faces, photos, proof, sounds[0]


def interval(base, test):
    a = np.asarray(base, dtype=float)
    b = np.asarray(test, dtype=float)
    if (
        a.shape != b.shape
        or a.ndim != 1
        or len(a) < 2
        or np.min(a) < 0
        or np.min(b) < 0
    ):
        raise ValueError("Invalid paired counts")
    rng = np.random.default_rng(intervals.SEED)
    sample_ids = rng.integers(0, len(a), (intervals.DRAWS, len(a)))
    d = (b - a)[sample_ids].mean(axis=1)
    left, right = np.quantile(d, [0.025, 0.975])
    return dict(
        a=a.sum(),
        b=b.sum(),
        ratio=a.sum() / b.sum() if a.sum() and b.sum() else np.nan,
        base_subjects=(a > 0).sum(),
        test_subjects=(b > 0).sum(),
        worse=(b > a).sum(),
        better=(b < a).sum(),
        new=((a == 0) & (b > 0)).sum(),
        mean_change=(b - a).mean(),
        low=left,
        high=right,
    )


def counts(records):
    require(
        len(records) == 2 * len(TRANSFER) * len(TIMES)
        and set(records.key) == set(TRANSFER)
        and set(records.ticks) == set(TIMES)
        and not records.duplicated(["job", "ticks"]).any()
        and records.seed.eq(records.key.str[-2:].astype(int) + 384031).all()
        and records.job.str[-2:].equals(records.key.str[-2:])
        and records.packets.eq((records.ticks + 15) // 16).all(),
        "Incomplete mixed-sound comparison",
    )
    for n, q in records.groupby("ticks"):
        for m in (
            "dark_ticks",
            "black_ticks",
            "display_dark_ticks",
            "display_black_ticks",
            "bright_ticks",
            "jump_ticks",
            "frozen",
            "late",
        ):
            h = q.assign(arm=q.job.str[:4]).pivot(index="key", columns="arm", values=m)
            require(
                set(h) == {"mixc", "mixx"} and h.notna().all().all(), "Missing control"
            )
            yield dict(ticks=n, metric=m, **interval(h.mixc, h.mixx))


def analyze(root, keys=TRANSFER):
    samples, faces, photo, proof = [], [], [], []
    pairs = []
    readers = []
    sounds = set()
    for key in keys:
        d, f, p, t, s = pair(root, key)
        samples.extend(d)
        faces.extend(f)
        photo.extend(p)
        proof.append(dict(key=key, **t))
        sounds.add(s)
        pairs.append((t["base"], t["guarded"]))
        readers.extend(["mixpost" + s + key[-2:] for s in "cx"])
    require(len(sounds) == 1, "Mismatched soundtracks")
    motion = longitudinal.arms(root, readers, seconds=900)
    return dict(
        records=pd.DataFrame(samples),
        face=pd.DataFrame(faces),
        appearance=pd.DataFrame(photo),
        proof=pd.DataFrame(proof),
        movement=pd.DataFrame(validation.clean_motion(motion, root, pairs)),
    )


def effects(motion, faces):
    for k in LAGS:
        d = motion[motion.lag == k].sort_values("key")
        require(
            tuple(d.key) == tuple(TRANSFER)
            and np.allclose(d.ratio, d.b / d.a, rtol=3e-6),
            "Lost movement",
        )
        v = np.log(d.ratio.to_numpy())
        m, lo, hi = np.exp(intervals.bootstrap(v[:, None])).ravel()
        yield dict(measure="displacement", lag=k, mirror=-1, median=m, low=lo, high=hi)
    for flip in (0, 1):
        for sec, col in [
            ("all", "low_fraction"),
            ("all", "open_fraction"),
            ("dense", "partial_ms"),
        ]:
            d = faces[(faces.mirror == flip) & (faces.section == sec)].pivot(
                index="key", columns="arm", values=col
            )
            require(
                tuple(d.index) == tuple(TRANSFER) and set(d) == {"original", "guarded"},
                "Lost paired face readings",
            )
            v = (d.guarded - d.original).to_numpy()
            m, lo, hi = np.array(intervals.bootstrap(v[:, None])).ravel()
            yield dict(measure=col, lag=0, mirror=flip, median=m, low=lo, high=hi)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    data = analyze(a.root)
    data["rates"] = pd.DataFrame(counts(data["records"]))
    data["effects"] = pd.DataFrame(effects(data["movement"], data["face"]))
    for k, v in data.items():
        tables.save(a.out / f"challenge_{k}.csv", v)
    print(data["rates"].query("ticks==22528").round(3).to_string(index=False))
    print(data["effects"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
