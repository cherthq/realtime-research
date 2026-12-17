"""Separate changes in data movement from changing the numerical kernel."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3 import panels
from phase3.records.common import cohort, finished, pairing

from .decode_graph import ARMS as VAE_ARMS
from .service import ARMS as PAUSE_ARMS
from .transfer_report import CLIPS, OFFSETS

JOBS = {
    "layout768": ("locked", "layout", "released"),
    "tile768": ("tile", "tileLast"),
}
REPEAT = "confirm768"
WIDTHS = {"confirm512": 512, "confirm640": 640, REPEAT: 768}
HELD = [3, 11, 19, 27]
ARMS = tuple(m for methods in JOBS.values() for m in methods)
MARKS = ("key", "shift")


def clips(root, job, mode):
    c = pd.DataFrame(panels.validated(root, job))
    return c[c.method == mode].set_index(list(MARKS)).sort_index()


def read(root, job):
    path = root / job
    tracing = job in {"service768", "capture768"}
    second = job in WIDTHS or tracing
    width = WIDTHS.get(job, 768)
    m = ("layout",) if width < 768 else JOBS["layout768" if second else job]
    if tracing:
        m = VAE_ARMS if job == "capture768" else PAUSE_ARMS
    calls = 320 if second else 88
    meta = json.loads((path / "protocol.json").read_text())
    done = finished(root, job, thermal=True)
    dense = job == "tile768"
    if not (
        (meta["width"], meta["height"]) == (width, width * 3 // 4)
        and meta["freeze_text"]
        and not meta["cue_cache"]
        and meta["av_rows"]
        and meta["workspace"]
        and meta["reuse_history"] == "single"
        and meta["prepared_audio"] == "graph"
        and meta["seed"] == (41917 if second else 911)
        and meta["seed_offset"] == (51889 if second else 0)
        and meta["dense"] == dense
        and bool(meta.get("service")) == (job == "service768")
        and bool(meta.get("capture_decoder")) == (job == "capture768")
        and meta["rest_ms"]
        == ({512: 500, 640: 1900, 768: 5400}[width] if second else 4500)
        and meta["period_ms"] == 1280
        and tuple(meta["methods"]) == m
        and done["clips"] == len(m) * (32 if second else 8)
        and not done["release"]
        and not done["graphs"]["eager"]
    ):
        raise ValueError("Incorrect geometry, phase or graph")
    stats = done["interventions"]
    deferred = len(m) if tracing else int("released" in m)
    if not (
        bool(stats["dense"].get("dense", 0)) == dense
        and not stats["dense"].get("masked")
        and stats["bytes"] == len(m) * (calls + 2) * 32 * width * (width * 3 // 4) * 3
        and stats["layout"]["verified"] > 0
        and stats["layout"]["fused"] > 0
        and not stats["layout"].get("fallback", 0)
        and stats["snapshots"]["issued"] == deferred * (calls // 2 + 1)
        and stats["snapshots"]["expired"] == deferred * (calls // 2 + 1)
    ):
        raise ValueError(f"Missing graph, decoder, or copy coverage: {stats}")
    fields = ["seed", "offset", "pause", "first_ticks", "noise_sha"]
    expected = clips(root, job, m[0])
    base = expected if second else clips(root, "download", "locked")
    if tracing:
        base = clips(root, REPEAT, "released")
    if second:
        source = json.loads(panels.CASES.read_text())
        recipe = {
            (r["key"], s): (r["seed"] + 51889, r["offset"] + s)
            for r in source
            for s in HELD
        }
        inputs = expected[["seed", "offset"]]
        if not (
            inputs.first_valid_index() is not None
            and expected.first_ticks.eq(23).all()
            and {idx: tuple(v) for idx, v in inputs.iterrows()} == recipe
        ):
            raise ValueError("Unmatched repeated start or noise seed")
    proof = []
    for mode in m:
        c = clips(root, job, mode)
        if not base[fields].equals(c[fields]):
            raise ValueError("Changed clip input, noise or speech alignment")
        for name in ("digest", "full_sha", "latent_sha"):
            if not c[name].equals(expected[name]):
                raise ValueError("Decoder or ownership changed the output")
        proof.append(
            pd.DataFrame(
                {
                    "method": mode,
                    "same_frames": c.full_sha.eq(base.full_sha),
                    "same_latent": c.latent_sha.eq(base.latent_sha),
                    "same_crop": c.digest.eq(base.digest),
                }
            ).reset_index()
        )
    pairing(root, job)
    d = pd.DataFrame(rows(path, "packets.jsonl"))
    fields = (
        "audio_encode",
        "state_prepare",
        "denoise",
        "video_decode",
        "readback_and_history",
    )
    if not d.stages.map(lambda stages: set(stages) == set(fields)).all():
        raise ValueError("Missing or unexpected timing stage")
    for s in fields:
        d[s] = d.stages.map(lambda r, s=s: r[s])
    d["outside"] = d.ms - d[list(fields)].sum(axis=1)
    return pd.concat(proof, ignore_index=True), d.drop(columns="stages")


def export(root):
    q, t = zip(*(read(root, job) for job in JOBS), strict=True)
    return {
        "layout_agreement": pd.concat(q, ignore_index=True),
        "layout_times": pd.concat(t, ignore_index=True),
    }


def audit(proof, data, methods=ARMS, *, repeat=False):
    groups = {"key": CLIPS, "shift": OFFSETS, "method": methods}
    if repeat:
        groups.update(
            key=[x["key"] for x in json.loads(panels.CASES.read_text())], shift=HELD
        )
        if methods not in (JOBS["layout768"], PAUSE_ARMS, VAE_ARMS):
            raise ValueError("Require every repeated control")
    cohort(proof, **groups)
    d = data.sort_values(["key", "shift", "method", "tick"])
    i = ["key", "shift", "method"]
    count = d.groupby(i).size().reset_index(name="n")
    cohort(count, **groups)
    sig = ["same_frames", "same_latent", "same_crop"]
    exact = (
        proof
        if methods in (VAE_ARMS, PAUSE_ARMS)
        else proof[proof.method.isin(JOBS["layout768"])]
    )
    if not (
        proof[sig].isin([True, False]).all().all()
        and exact[sig].all().all()
        and (count.n % 2 == 0).all()
        and count.n.sum() == len(methods) * (320 if repeat else 88)
        and count.groupby(list(MARKS)).n.nunique().eq(1).all()
        and d.tick.eq(16 * d.groupby(i).cumcount()).all()
        and np.isfinite(data.select_dtypes("number")).all().all()
        and d.ms.gt(d.denoise).all()
        and d[["outside", "audio_encode", "state_prepare"]].ge(0).all().all()
        and np.allclose(
            d["outside"]
            + d[
                [
                    "audio_encode",
                    "state_prepare",
                    "denoise",
                    "video_decode",
                    "readback_and_history",
                ]
            ].sum(axis=1),
            d.ms,
            rtol=0,
            atol=0.01,
        )
        and d.denoise.gt(0).all()
        and d.readback_and_history.gt(0).all()
        and d.video_decode.gt(0).all()
        and d.peak.ge(d.allocated).all()
    ):
        raise ValueError("Lost comparison or invalid packet timings")
    q = proof.groupby("method")[sig].sum()
    seq = d.groupby([*i, d.tick // 32]).ms.sum().groupby(level="method")
    front = d[d.tick.mod(32).eq(0)].groupby("method")
    q["p50"] = seq.median()
    q["p95"] = seq.quantile(0.95)
    q["front95"] = front.ms.quantile(0.95)
    q["slowest"] = d.groupby("method").ms.max()
    q["late"] = d.ms.gt(640).groupby(d.method).sum()
    q["denoise"] = front.denoise.median()
    q["decoder"] = front.video_decode.median()
    q["copy"] = front.readback_and_history.median()
    q["peak_gib"] = d.groupby("method").peak.max() / 2**30
    if "locked" in methods:
        base = q.loc["locked"]
        q["service"] = q.late.eq(0) & q.p50.lt(base.p50) & q.p95.lt(base.p95)
    return q


def measured_grid(root, job, method, iq, keys=CLIPS):
    from phase3 import score_iqa, score_phonetic

    pk = list(panels.ID)

    timing = root / ("ph-" + job)
    check = finished(root, "ph-" + job)
    if not (
        check["weights"] == score_phonetic.WEIGHT
        and check["model"] == score_phonetic.MODEL
        and check["source"] == job
        and finished(root, "iq-" + iq)["weights"] == score_iqa.SHA
    ):
        raise ValueError("Different metric or source")
    v = clips(root, job, method)
    s = pd.DataFrame(rows(timing, "speech.jsonl", "rows")).set_index(pk)
    shape = pd.DataFrame(
        rows(root / (job + "-shape"), "shape.jsonl", "clips")
    ).set_index(pk)
    img = pd.DataFrame(rows(root / ("iq-" + iq), "technical.jsonl", "rows"))
    ratings = img[img.job.eq(job)].pivot(columns="width", index=pk, values="mean")
    ref = v.reset_index().set_index(pk)
    ref = ref.loc[ref.index.get_level_values("key").isin(keys)]
    for h in (s, shape):
        if not ref.digest.equals(h.loc[ref.index, "digest"]):
            raise ValueError("Unmatched measurement")
    have_shape = shape.loc[ref.index]
    return (
        ref[["seed", "offset", "digest", "noise_sha"]]
        .assign(
            speech=s.lag_ms,
            movement=have_shape.movement,
            missing=have_shape.missing,
            lag=have_shape.lag_ms,
            score512=ratings[512],
            score640=ratings[640],
        )
        .reset_index()
        .set_index(list(MARKS))
        .sort_index()
    )


def image_data(root):
    def panel(job, method, iq):
        return measured_grid(root, job, method, iq)

    c, m, k = (
        panel(
            j, "balance" if j != "tile768" else "tile", "sizes" if j != "tile768" else j
        )
        for j in ("wide6", "ceiling", "tile768")
    )
    changed = panel("tile768", "tileLast", "tile768")
    if not k.equals(changed.assign(method="tile")):
        raise ValueError("Different results from identical pixels")
    if not (
        m.noise_sha.equals(k.noise_sha)
        and c[["seed", "offset"]].equals(m[["seed", "offset"]])
        and m[["seed", "offset"]].equals(k[["seed", "offset"]])
        and m.digest.equals(clips(root, "layout768", "layout").digest)
    ):
        raise ValueError("Unmatched inputs or pixels")
    return pd.concat(
        [
            d.assign(method=name).reset_index()
            for name, d in (("grid640", c), ("grid768", m), ("tile768", k))
        ]
    ).drop(columns=["noise_sha", "digest"])


def images(data):
    cohort(data, key=CLIPS, shift=OFFSETS, method=["grid640", "grid768", "tile768"])
    metrics = ["speech", "movement", "missing", "lag", "score512", "score640"]
    if not (
        np.isfinite(data[metrics]).all().all()
        and data[["speech", "lag"]].mod(40).eq(0).all().all()
        and data[["movement", "score512", "score640"]].gt(0).all().all()
    ):
        raise ValueError("Incomplete speech or quality evidence")
    by = data.assign(absolute=data.speech.abs(), mouth=data.lag.abs()).groupby("method")
    return by[[*metrics, "absolute", "mouth"]].median()
