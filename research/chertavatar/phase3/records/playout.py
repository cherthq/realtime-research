"""Packet timing, scheduling and delivery across matched replays."""

import itertools
import json

import numpy as np
import pandas as pd

from phase2 import analyze
from phase2.sound import check as check_audio

from .. import panels, report
from .common import KEY, cohort, finished


def leads(root):
    """Count missed or censored events before comparing observed crossings."""
    finished(root, "lead", thermal=True)
    src = json.loads((root / "lead" / "protocol.json").read_text())
    if not src.get("restart_only"):
        raise ValueError("Need exact silence before the same marked restart")
    c, p, _ = report.comparison(root, "lead", control="listen7")
    timings = report.timings(c, p)
    if timings.blocks.nunique() != 1:
        raise ValueError("Unpaired restart clips")
    return c[
        KEY
        + [
            "ref",
            "phase",
            "edge",
            "miss",
            "ref_edge",
            "absolute",
            "signed",
            "missing",
            "reopen_ms",
            "reopen_seen",
            "reference_seen",
            "word_mae",
            "excursion",
            "quiet_n",
            "false_open",
            "missed_active",
            "same_state",
            "same_rgb",
        ]
    ]


def delivery(root):
    """Validate the packetized playback mask against all original boundaries."""
    folder = root / "delivery"
    d = pd.DataFrame(analyze.rows(folder, "delivery.jsonl", "boundaries"))
    meta = finished(root, "delivery")
    if meta["job"] != "final":
        raise ValueError("Incompatible codec input")
    keys = [*KEY, "mode", "t"]
    raw = analyze.rows(root / "final-seams", "seams.jsonl", "clips")
    expected = [
        tuple(x[k] for k in KEY) + (b["type"], b["t"], v)
        for x in raw
        for b in x["boundaries"]
        for v in ("raw", "single16", "group32")
        if v != "single16" or x["method"] != "native"
    ]
    if sorted(d[keys + ["variant"]].itertuples(index=False, name=None)) != sorted(
        expected
    ):
        raise ValueError("Missing encoded boundaries")
    if not (d.bytes.gt(0) == d.variant.ne("raw")).all() or not np.allclose(
        d.absolute, d.span * d.visible
    ):
        raise ValueError("Bad packet mask")
    # Always count byte totals once per clip, irrespective of boundary count.
    by_clip = d.groupby([*KEY, "variant"]).bytes
    if by_clip.nunique().max() != 1:
        raise ValueError("Inconsistent byte totals")
    g = d.groupby(["method", "mode", "variant"])
    return g.agg(
        n=("visible", "size"),
        jump=("visible", "median"),
        face=("face", "median"),
        peak=("peak", "median"),
        peak95=("peak", lambda x: x.quantile(0.95)),
        abs_jump=("absolute", "median"),
    ).reset_index(), by_clip.first().groupby(["method", "variant"]).sum().reset_index()


def cadence(root):
    """Score independent or predictive H.264 groups on the same full clips."""
    from ..cadence import SPANS

    meta = finished(root, "cadence")
    if meta["job"] != "final" or meta["av"] != finished(root, "delivery")["av"]:
        raise ValueError("Different packet sources or codec versions")
    records = analyze.rows(root / "cadence", "coded.jsonl", "rows")
    expected = {
        tuple(row[k] for k in KEY) + (span,): len(row["ms"])
        for row in panels.validated(root, "final")
        for span in SPANS
        if row["method"] in ("checkpoint", "balance")
    }
    fields = ["join_step", "join_error", "join_face"]
    summary = []
    for row in records:
        key = [*KEY, "span"]
        n = expected.pop(tuple(row[k] for k in key), None)
        if (
            n is None
            or n < 2
            or any(len(row[k]) != n for k in ("sizes", "ms"))
            or any(len(row[k]) != n - 1 for k in fields)
            or min(row["sizes"]) <= 0
            or min(row["ms"]) <= 0
        ):
            raise ValueError("Missing packet or boundary")
        values = {
            **{k: row[k] for k in ("psnr", "all_error", "all_p95")},
            "bytes": sum(row["sizes"]),
            "encode_ms": np.median(row["ms"]),
            "encode95": np.percentile(row["ms"], 95),
            **{k: float(np.mean(row[k])) for k in fields},
            "worst": max(row["join_error"]),
        }
        if not np.isfinite(list(values.values())).all():
            raise ValueError("Invalid codec result")
        summary.append({**{k: row[k] for k in key}, "packets": n, **values})
    if expected:
        raise ValueError("Incomplete packet cadence study")
    return pd.DataFrame(summary)


def sent_speech(row):
    """The renderer logs the *end* of an irrevocable packet, in 48 kHz samples."""
    packets = [e for e in row["events"] if e["event"] == "sent_speech"]
    published = [(p[0] + p[1]) * 1920 for p in row["packets"] if p[2]]
    if [p["sent"] for p in packets] != published:
        raise ValueError("Speech end clock disagrees with delivered video")
    return packets


def join_events(root):
    """Cross-check optional packet selections against actual send events."""
    data = []
    for job in ["stitch", "stitchcut"]:
        for r in analyze.rows(root / job, "playback.jsonl", "turns"):
            events = [e for e in r["events"] if e["event"].startswith("join_")]
            if r["mode"] != "stitch7" and events:
                raise ValueError("Optional branch in the control")
            if r["stats"].get("join_failed", 0):
                raise ValueError("The independent encoder failed")
            packets = sent_speech(r)
            offered = [x for x in events if x["event"] == "join_offered"]
            selected = [x for x in events if x["event"] == "join_selected"]
            sent = {x["sent"]: x for x in packets}
            for e in selected:
                boundary = e["sent"] + 16 * 1920
                p = sent[boundary]
                after = sent.get(e["next_end"])
                if (
                    (boundary // 1920 - 25) % 32
                    or e["next_end"] != boundary + 16 * 1920
                    or p["epoch"] != e["epoch"]
                    or p["time"] < e["time"]
                    or min(e["encode_ms"], e["spare_ms"]) < 0
                    or r["cut_ms"] is None
                    and (
                        after is None
                        or after["rendered"] > p["time"]
                        or after["epoch"] != p["epoch"]
                    )
                ):
                    raise ValueError("Broken paired join or publication order")
            speech = [p for p in r["packets"] if p[2]]
            data.append(
                {
                    "job": job,
                    "method": r["mode"],
                    "case": r["name"],
                    "phase": r["phase"],
                    "eligible": sum(
                        (p["sent"] // 1920 - 25) % 32 == 0 and p["epoch"] == q["epoch"]
                        for p, q in itertools.pairwise(packets)
                    ),
                    "offered": len(offered),
                    "selected": len(selected),
                    "expired": sum(e["event"] == "join_expired" for e in events),
                    "avoided": sum(e["event"] == "join_stale" for e in events),
                    "spare_ms": min((x["spare_ms"] for x in selected), default=0),
                    "encoding_ms": sum(x["encode_ms"] for x in selected),
                    "byte_cost": sum(x["bytes_delta"] for x in selected),
                    "video_bytes": sum(r["video_bytes"]),
                    "speech_packets": len(speech),
                    "compute_ms": sum(p[5] for p in speech),
                    "latest_ms": max(p[5] for p in speech),
                }
            )
    result = pd.DataFrame(data)
    check_joins(result)
    return result


def check_joins(data):
    for job in ("stitch", "stitchcut"):
        cut = job == "stitchcut"
        d = data[data.job == job]
        cohort(
            d,
            method=["stream7", "carry7", "stitch7"],
            case=["answer"] if cut else ["math", "answer", "search"],
            phase=[16, 0, 24, 8, 20, 26, 30, 14] if cut else range(0, 32, 4),
        )
    if (
        len(data) != 96
        or (data.offered < data.selected + data.expired + data.avoided).any()
        or data.loc[data.method.ne("stitch7"), "offered"].ne(0).any()
        or (
            data.loc[data.job.eq("stitch"), "selected"]
            > data.loc[data.job.eq("stitch"), "eligible"]
        ).any()
        or not np.isfinite(data.select_dtypes("number")).all().all()
        or data.speech_packets.lt(1).any()
        or data.video_bytes.le(0).any()
    ):
        raise ValueError("Invalid fallback ledger")


def overlap_budget(root, job):
    """Positive is spare time. Boundary 0 is a new block, 16 is a midpoint."""
    values = []
    for r in analyze.rows(root / job, "playback.jsonl", "turns"):
        packets = sent_speech(r)
        for i, (p, q) in enumerate(itertools.pairwise(packets)):
            tick, leftover = divmod(p["sent"], 1920)
            if leftover or q["sent"] - p["sent"] != 16 * 1920:
                raise ValueError("Unexpected speech timeline")
            if p["epoch"] != q["epoch"]:
                continue
            phase = (tick - 25) % 32
            ms = (p["time"] - q["rendered"]) * 1000
            if phase not in (0, 16) or not np.isfinite(ms):
                raise ValueError("Unknown phase or time")
            values.append(
                {
                    "job": job,
                    "method": r["mode"],
                    "case": r["name"],
                    "phase": r["phase"],
                    "i": i,
                    "boundary": phase,
                    "ms": ms,
                    "encoded_ms": (p["encoded"] - q["rendered"]) * 1000,
                }
            )
    return pd.DataFrame(values)


def playback(root, regular=("play4",), stops=("playcut",), *, control="stream7"):
    movie = []
    for job in (*regular, *stops):
        counter = json.loads((root / job / "counters.json").read_text())
        if counter.get("thermal_us") != {"HW": 0, "SW": 0} or counter["replays"] <= 0:
            raise ValueError(f"Invalid playback counters for {job}")
        p = json.loads((root / job / "protocol.json").read_text())
        data = analyze.rows(root / (job + "-sc"), "movies.jsonl", "clips")
        actual = [(r["job"], r["name"], r["method"], r["phase"]) for r in data]
        if sorted(actual) != sorted(
            itertools.product([job], p["traces"], p["methods"], p["phases"][:1])
        ):
            raise ValueError("Unpaired playback movies")
        movie.extend(data)
    movies = pd.DataFrame(movie)
    normal = analyze.playback_trials(root, regular)
    cuts = analyze.cut_trials(root, stops)
    analyze.playback_summary(normal, control=control)
    analyze.cut_summary(cuts)
    if normal.groupby("case").input_sha.nunique().max() != 1:
        raise ValueError("Replays changed PCM")
    return {
        "turns": normal.drop(columns="input_sha"),
        "cuts": cuts,
        "movies": movies,
        "sound": pd.DataFrame(check_audio(root, movies, control=control)),
    }


def verify_replays(load, prompt, *, recent=False, experiment=None):
    prefix = "recent_" if recent else ("cue_" if prompt else "")
    protocols = (
        (
            "talk",
            "talkcut",
            ("stream7", "cue7", "natural7", "balance7", "carry7"),
            ("stream7", "balance7", "carry7"),
            ("math", "answer", "search"),
            8,
        )
        if prompt
        else (
            "play4",
            "playcut",
            ("stream7", "smooth7", "paired7", "smoothpair7"),
            ("stream7", "smooth7"),
            ("math", "answer"),
            4,
        )
    )
    control = "carry7" if recent else ("cue7" if prompt else "stream7")
    if experiment is not None:
        if recent or not prompt:
            raise ValueError("Use the cue policy and original clock")
        run, modes = {
            "packed": ("pack", ("stream7", "carry7", "joint7", "tracked7")),
            "stitched": ("stitch", ("stream7", "carry7", "stitch7")),
            "isolated": ("isolate", ("stream7", "source7", "exact7", "joint7")),
        }[experiment]
        prefix, control = experiment + "_", modes[1]
        protocols = (run, run + "cut", modes, modes, ("math", "answer", "search"), 4)
    job, cut_job, arms, stops, traces, step = protocols
    turns, cuts = load(prefix + "turns"), load(prefix + "cuts")
    if recent:
        job, cut_job = "recent", "recentcut"
        arms = stops = ("stream7", "carry7", "recent7")
        traces = ("math", "answer", "search")
    cohort(
        turns,
        case=traces,
        mode=arms,
        phase=[12, 20, 4, 28] if recent else range(0, 32, step),
    )
    cohort(cuts, case=["answer"], method=stops, phase=[16, 0, 24, 8, 20, 26, 30, 14])
    expected = {16: 347, 0: 35, 24: 185, 8: 500, 20: 635, 26: 80, 30: 1015, 14: 1265}
    if not cuts.cut.eq(cuts.phase.map(expected)).all():
        raise ValueError("Cut phase and input time differ")
    if (
        not np.isfinite(turns[["delay", "gaps", "after_voice", "after_render"]])
        .all()
        .all()
    ):
        raise ValueError("Incomplete playback timing")
    for key in ("movies", "sound"):
        data = load(prefix + key)
        if set(data.job) != {job, cut_job}:
            raise ValueError("Missing normal or interrupted media")
        # The reference MP4 is scored once. Audio comparisons omit the
        # identity comparison, except when measuring each post-cut tail.
        cohort(
            data[data.job == job],
            name=traces,
            method=arms[1:] if key == "sound" else arms,
            phase=[12] if recent else [16],
        )
        cohort(data[data.job == cut_job], name=["answer"], method=stops, phase=[16])
    print(
        analyze.playback_summary(
            turns,
            control=control,
            archived=True,
        )
        .round(2)
        .to_string()
    )
    print(analyze.cut_summary(cuts).round(2).to_string())


def verify_codec(packets, cadence_table, bytes_table):
    from ..cadence import SPANS

    expected = (
        packets[packets.method.isin(["checkpoint", "balance"])].groupby(KEY).size()
    )
    actual = cadence_table.pivot(index=KEY, columns="span", values="packets")
    if (
        set(actual.columns) != set(SPANS)
        or not actual.index.equals(expected.index)
        or not actual.eq(expected, axis=0).all().all()
        or not cadence_table.bytes.gt(0).all()
    ):
        raise ValueError("Inconsistent codec inputs")
    single = cadence_table[cadence_table.span == 1].groupby("method").bytes.sum()
    sizes = bytes_table[bytes_table.variant == "single16"].set_index("method").bytes
    if not sizes.loc[single.index].eq(single).all():
        raise ValueError("Independent encodes did not reproduce baseline sizes")


def scheduling(root, confirm):
    """Pair every start position, without treating the virtual clock as playback."""
    name = "test-clock" if confirm else "first-clock"
    x = pd.read_csv(root / (name + ".csv"))
    trials = (
        ("normal", "provider", "wire80", "wire120", "combined120", "later4", "later5")
        if confirm
        else (
            "normal",
            "provider",
            "gpu",
            "receipt",
            "combined40",
            "combined80",
            "later3",
        )
    )
    arms = (
        ("carry7", "recent7")
        if confirm
        else ("carry7", "inset7", "budget7", "lead7", "guard7", "safe7", "recent7")
    )
    packets = (20, 120, 240) if confirm else (100, 200)
    speeds = {(0.36, 0.235), (0.415, 0.27)} if confirm else {(0.37, 0.24), (0.43, 0.30)}
    x["speed"] = list(zip(x.front, x.suffix))
    cohort(
        x, challenge=trials, mode=arms, phase=range(32), packet_ms=packets, speed=speeds
    )
    metrics = ["wait_ms", "stalls_ms", "late", "evaluations"]
    if (
        not np.isfinite(x[metrics]).all().all()
        or x[metrics].lt(0).any().any()
        or not x.transport.eq(0.04).all()
    ):
        raise ValueError("Invalid clock observations")
    ids = ["challenge", "speed", "packet_ms", "phase"]
    ctl = x[x["mode"] == "carry7"][ids + ["wait_ms", "stalls_ms"]]
    d = x.merge(ctl, on=ids, suffixes=("", "_control"), validate="many_to_one")
    d["delta"] = d.wait_ms - d.wait_ms_control
    d["earlier"] = d.delta < -0.05
    d["later"] = d.delta > 0.05
    d["stall"] = d.stalls_ms > 0.05
    d["added"] = d.stall & d.stalls_ms_control.le(0.05)
    d["worse"] = d.stalls_ms > d.stalls_ms_control + 0.05
    return (
        d.groupby(["challenge", "mode"])
        .agg(
            n=("phase", "size"),
            median=("wait_ms", "median"),
            p95=("wait_ms", lambda v: v.quantile(0.95)),
            paired=("delta", "median"),
            earlier=("earlier", "sum"),
            later=("later", "sum"),
            stalls=("stall", "sum"),
            new_stalls=("added", "sum"),
            longer=("worse", "sum"),
            worst=("stalls_ms", "max"),
            late=("late", "sum"),
            calls=("evaluations", "mean"),
        )
        .reset_index()
        .assign(panel="confirm" if confirm else "screen")
    )


def response_table(root):
    """Recompute the selection with NumPy, independent of the GPU implementation."""
    p = json.loads((root / "sinkprobe" / "bands.json").read_text())
    obs = sorted(
        analyze.rows(root / "sinkprobe", "response.jsonl", "rows"),
        key=lambda r: (r["key"], r["tick"], r["pass_id"]),
    )
    people = ["case-1-call02", "case-1-call07"]
    cohort(pd.DataFrame(obs), key=people, tick=[0, 32, 64], pass_id=range(3))
    n = len(p["index"])
    diff = np.array([r["shift"] for r in obs])
    initial = np.array([r["base"] for r in obs])
    if (
        diff.shape != (18, 2, n, 4)
        or not np.isfinite(diff).all()
        or initial.shape != (18, 4)
        or not np.isfinite(initial).all()
        or len(set(p["index"])) != n
        or p["delta"] != 0.64
    ):
        raise ValueError("Incomplete temporal anchor probes")
    delta = diff.reshape(2, 3, 3, 2, n, 4).mean(axis=(1, 2))
    weight = delta @ (np.arange(4) / 6)
    score = weight[:, 0].mean(0)
    mask = (weight[:, 0] > 0).all(0) & (score >= 0.2 * score.max())
    if list(np.array(p["index"])[mask]) != p["selected"]:
        raise ValueError("Spectral selection failed replication")
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "key": key,
                    "band": p["index"],
                    "selected": mask,
                    "rate": p["rate"],
                    "before": initial[9 * i : 9 * (i + 1)].sum(1).mean(),
                    "closer": delta[i, 0].sum(1),
                    "further": delta[i, 1].sum(1),
                    "near_score": weight[i, 0],
                    "far_score": weight[i, 1],
                }
            )
            for i, key in enumerate(people)
        ]
    )


def verify_video_grid(turns, movies, audio):
    cases = ("math", "answer", "search")
    cohort(turns, case=cases, mode=["grid512", "grid640"], phase=list(range(0, 32, 4)))
    cohort(
        movies, job=["gridlow", "gridhigh"], name=cases, phase=[16], method=["carry7"]
    )
    cohort(audio, name=cases)
    for job, w, h in (("gridlow", 512, 384), ("gridhigh", 640, 480)):
        records = movies[movies.job == job]
        if not (
            records.width.eq(w) & records.height.eq(h) & records.frames.gt(25)
        ).all():
            raise ValueError("Wrong video grid")
    if (
        not turns.groupby(["case", "phase"]).marker.nunique().eq(1).all()
        or not np.isfinite(turns[["delay", "gaps"]]).all().all()
    ):
        raise ValueError("Unmatched playback clock")
    return analyze.playback_summary(turns, control="grid512", archived=True)
