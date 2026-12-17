"""Validate the edit ledger against independent send and decoder observations."""

import itertools

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort
from phase3.records.playout import playback, sent_speech

from .waiting import PACKET, SOURCES
from .warm import CUTS

MODES = ("carry7", "chunks7", "stitch7", "split7")
JOIN = ["case", "phase", "tick", "offset"]
FS = 1920


def ledger(record, ref):
    m = record["mode"]
    ids = {"case": record["name"], "mode": m, "phase": record["phase"]}
    cut = record["cut_ms"] is not None
    packets = sent_speech(record)
    sent = {e["sent"] // FS: e for e in packets}
    wire = record["wire_seams"]
    expect = [
        x["sent"] // FS
        for x, y in itertools.pairwise(packets)
        if x["epoch"] == y["epoch"]
        and (x["sent"] // FS - 25) % 32 == 0
        and x["samples"] == 16 * FS
    ]
    if [w["tick"] for w in wire] != expect:
        raise ValueError("Missing decoded observation")
    events = record["events"]
    tails = [e for e in events if e["event"] == "video_tail"]
    joins = [e for e in events if e["event"] == "join_selected"]
    if (tails and m not in ("chunks7", "split7")) or (joins and m != "stitch7"):
        raise ValueError("Alternative encoder on a control")
    active = set()
    for e in tails:
        t = e["boundary"]
        if (
            t not in sent
            or t * FS != e["sent"]
            or (t - 25) % 32
            or e["time"] < sent[t]["time"]
            or sent[t]["samples"] != 16 * FS
            or e["available_ms"] <= 0
            or min(e["elapsed_ms"], e["encode_ms"]) < 0
        ):
            raise ValueError("Split receiver deadline or order violation")
        if e["selected"]:
            if m != "split7" or e["cancelled"] or e["epoch"] != sent[t]["epoch"]:
                raise ValueError("Stale video tail")
            if not cut and (t + 16 not in sent or sent[t + 16]["rendered"] > e["time"]):
                raise ValueError("Replacement was not ready")
            active.add(t)
    for e in joins:
        t = e["sent"] // FS + 16
        if (
            e["next_end"] != FS * (t + 16)
            or t not in sent
            or sent[t]["epoch"] != e["epoch"]
        ):
            raise ValueError("Wrong branch")
        active.add(t)
    if (not cut and not active.issubset(set(expect))) or len(active) != len(
        joins
    ) + sum(e["selected"] for e in tails):
        raise ValueError("Unaccounted join")
    edges = [
        {
            **ids,
            **w,
            "offset": sent[w["tick"]]["response_start"] // FS + 16,
            "edited": w["tick"] in active,
        }
        for w in wire
    ]

    def clock(r):
        return [tuple(p[:3] + p[6:]) for p in r["packets"]]

    match = clock(record) == clock(ref)
    identical = record["video_digests"] == ref["video_digests"]
    return {
        **ids,
        "eligible": len(expect),
        "selected": len(active),
        "split_packets": len(tails),
        "margin": min((e["available_ms"] for e in tails), default=0),
        "miss": sum(e["cancelled"] for e in tails),
        "fault": sum(e["event"] in ("join_failed", "video_tail_error") for e in events),
        "same_timeline": match,
        "same_video": identical,
        "packet_cost": sum(e["encode_ms"] for e in tails + joins),
    }, edges


def export(root):
    data = playback(root, ("tailturn",), ("tailcut",), control="carry7")
    edges = []
    for job, key in (("tailturn", "turns"), ("tailcut", "cuts")):
        records = rows(root / job, "playback.jsonl", "turns")
        baseline = {
            (r["name"], r["phase"]): r for r in records if r["mode"] == "carry7"
        }
        details = []
        for r in records:
            detail, observed = ledger(r, baseline[r["name"], r["phase"]])
            details.append(detail)
            if key == "turns":
                edges.extend(observed)
        data[key] = (
            data[key]
            .rename(columns={"method": "mode"})
            .merge(pd.DataFrame(details), on=PACKET, validate="1:1")
        )
    data["edges"] = pd.DataFrame(edges)
    return {"lane_" + k: d for k, d in data.items()}


def compare(turns, cuts, sound, movies, edges):
    cohort(turns, case=SOURCES, mode=MODES, phase=range(0, 32, 4))
    cohort(cuts, case=["answer"], mode=MODES, phase=CUTS)
    for data, variants in ((movies, MODES), (sound, MODES[1:])):
        cohort(data[data.job == "tailturn"], method=variants, name=SOURCES, phase=[16])
        cohort(data[data.job == "tailcut"], method=MODES, name=["answer"], phase=[16])
        if set(data.job) != {"tailturn", "tailcut"}:
            raise ValueError("Unexpected tail job")
    whole = pd.concat([turns, cuts], ignore_index=True)
    if (whole.margin.le(0) & whole.split_packets.gt(0)).any() or whole.selected[
        whole["mode"].isin(MODES[:2])
    ].ne(0).any():
        raise ValueError("Late video or invalid control")
    want = turns.set_index(PACKET)
    actual = edges.groupby(PACKET).edited.agg(["size", "sum"])
    if not (
        actual.index.isin(want.index).all()
        and (actual["size"].reindex(want.index, fill_value=0) == want.eligible).all()
        and (actual["sum"].reindex(want.index, fill_value=0) == want.selected).all()
        and edges["mode"].isin(MODES).all()
        and not edges.duplicated([*JOIN, "mode"]).any()
        and np.isfinite(edges.select_dtypes("number")).all().all()
        and edges.peak.ge(edges.step).all()
        and edges.peak.ge(edges.split).all()
        and edges.face_peak.ge(edges.face).all()
    ):
        raise ValueError("Incomplete timeline")
    # Compare every transition with exactly the same speech and visual offsets,
    # including fallbacks. Disclose how many are excluded.
    matched = edges[edges.groupby(JOIN).step.transform("size") == len(MODES)]
    summaries = []
    for name in MODES:
        x = turns[turns["mode"] == name]
        y = cuts[cuts["mode"] == name]
        z = matched[matched["mode"] == name]
        same = x[x.same_timeline]
        split = x[x.split_packets > 0]
        summaries.append(
            {
                "mode": name,
                "eligible": x.eligible.sum(),
                "selected": x.selected.sum(),
                "shared": len(z),
                "edited": z.edited.sum(),
                "matched": len(same),
                "identical": same.same_video.sum(),
                "margin": split.margin.min() if len(split) else 0,
                "bytes": x.video_bytes.sum(),
                "service": x.dispatch.median(),
                "fault": x.fault.sum() + y.fault.sum(),
                "median": x.delay.median(),
                "p95": x.delay.quantile(0.95),
                "clean": (
                    x.exact & ~x[["gaps", "inserted", "overlap", "late"]].any(axis=1)
                ).sum(),
                "cuts": (
                    ~y[
                        ["late_speech_packets", "sent_prefix_error", "sound_after_mute"]
                    ].any(axis=1)
                ).sum(),
                "hold": y.hold_ms.max(),
                "old": y.old_motion.max(),
                **{
                    tag: z[tag].median()
                    for tag in (
                        "step",
                        "split",
                        "exit",
                        "peak",
                        "motion",
                        "flash",
                        "face",
                        "face_peak",
                    )
                },
            }
        )
    return pd.DataFrame(summaries)
