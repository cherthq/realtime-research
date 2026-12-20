"""Read raw/codec matched region traces and check every source digest."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .face_report import spans
from .follow_regions import regions
from .follow_tracks import rows


def validate(job, archive, root):
    loc = root / job
    prot = json.loads((loc / "protocol.json").read_text())
    records = rows(loc / "decodes.jsonl")
    if not (loc / "complete.json").is_file():
        raise ValueError("Incomplete roll")
    if "portrait" not in prot:
        for name in sorted({r["arm"] for r in records}):
            key = name.split("-")[1]
            base = rows(archive / ("longw" + key[-2:]) / "blocks.jsonl")
            hits = [r for r in records if r["arm"] == name]
            if any(r["sha"] != base[r["i"]]["sha"] for r in hits):
                raise ValueError("Unmatched whole block")
            yield {"job": job, "portrait": key, "checked": len(hits), "whole": True}
        return
    key = prot["portrait"]
    base = rows(archive / ("longc" + key[-2:]) / "blocks.jsonl")
    z = {(r["arm"], r["i"]): r for r in records}
    if len(z) != len(records):
        raise ValueError("Repeated probe")
    identical = 0
    n = 0
    for (name, i), r in z.items():
        if name == "plain":
            b = z["trim", i]
            if (
                b["latents"] != r["latents"]
                or b["state"] != r["state"]
                or len(b["latents"]) != 2
            ):
                raise ValueError("Mismatched latent sequence")
            n += 1
            identical += int(b["sha"] == r["sha"])
        if (name == "plain" or name.startswith(("restart-", "control-"))) and base[i][
            "sha"
        ] != r["sha"]:
            raise ValueError("Unmatched archived RGB")
        if "source" in r and (r["source"] - r["recipient"]) % 25:
            raise ValueError("Different audio phase")
    if n != sum(k[0] == "trim" for k in z):
        raise ValueError("Unmatched latent pairs")
    tape = loc / "replay.jsonl"
    roll = rows(tape) if tape.exists() else []
    if any(r["i"] != i or r["sha"] != base[i]["sha"] for i, r in enumerate(roll)):
        raise ValueError("Original roll differs")
    yield {
        "job": job,
        "portrait": key,
        "checked": n,
        "whole": False,
        "same_rgb": identical,
        "from_start": len(roll),
        "controls": sum(r["arm"].startswith(("restart-", "control-")) for r in records),
        "spliced": sum(
            r["arm"].startswith(("healthy-", "reverse-", "sham-")) for r in records
        ),
    }


def read(root, folder):
    source = root / folder
    total = json.loads((source / "complete.json").read_text())
    for row in total:
        path = source / row["name"]
        if (
            row["sha"]
            and hashlib.sha256(path.with_suffix(".mp4").read_bytes()).hexdigest()
            != row["sha"]
        ):
            raise ValueError("Damaged preview")
        frame = pd.read_csv(path.with_suffix(".csv"))
        if (
            frame.key.nunique() != 1
            or frame.arm.nunique() != 1
            or frame.duplicated(["area", "clock", "tick"]).any()
        ):
            raise ValueError("Ambiguous track")
        if set(regions(frame.key.iloc[0])) != set(frame.area):
            raise ValueError("Incomplete mask set")
        if not frame.groupby(["area", "clock"]).size().eq(row["frames"]).all():
            raise ValueError("Wrong track length")
        if set(frame.clock) != ({"raw", "h264"} if row["sha"] else {"raw"}):
            raise ValueError("Missing decode")
        yield frame.assign(folder=folder, clip=row["name"])


def duration(v):
    alarms = spans(np.asarray(v))
    return {
        "ticks": int(np.sum(v)),
        "events": len(alarms),
        "longest": max((b - a for a, b in alarms), default=0),
        "first": alarms[0][0] if alarms else None,
    }


def stats(t):
    # A common early baseline measured on the raw, unchanged split path.
    for (key, area), q in t.groupby(["key", "area"]):
        early = q[(q.arm == "plain") & (q.clock == "raw") & (q.tick < 800)].sort_values(
            "tick"
        )
        if not np.array_equal(early.tick, np.arange(800)):
            raise ValueError("Missing warm-up")
        warm = early[["y", "cb", "cr"]].median()
        cutoff = early.green.max() + 0.005
        for (folder, clip, arm, clock), data in q.groupby(
            ["folder", "clip", "arm", "clock"]
        ):
            z = data.sort_values("tick")
            if not np.all(np.diff(z.tick) == 1):
                raise ValueError("Gap in color clock")
            med = z[["y", "cb", "cr"]].median()
            delta = np.hypot(z.cb - warm.cb, z.cr - warm.cr)
            d = duration(z.green.to_numpy() > cutoff)
            if d["first"] is not None:
                d["first"] += int(z.tick.min())
            dark = duration(z.y.to_numpy() < warm.y / 2)
            yield dict(
                key=key,
                area=area,
                folder=folder,
                clip=clip,
                arm=arm,
                clock=clock,
                start=int(z.tick.min()),
                n=len(z),
                threshold=cutoff,
                peak=z.green.max(),
                at=int(z.loc[z.green.idxmax(), "tick"]),
                **d,
                y_med=med.y,
                y_change=med.y - warm.y,
                y05=z.y.quantile(0.05),
                y95=z.y.quantile(0.95),
                half_light=dark["ticks"],
                cb_change=med.cb - warm.cb,
                cr_change=med.cr - warm.cr,
                chroma_med=delta.median(),
                chroma95=delta.quantile(0.95),
            )


def controls(t):
    """Whole blocks and encoded frames evaluated on identical source ticks."""
    matches = t[t.arm.isin(["plain", "trim"]) | t.arm.str.startswith("whole-")].copy()
    matches.loc[matches.arm.str.startswith("whole-"), "arm"] = "whole"
    for (k, area), q in matches.groupby(["key", "area"]):
        arms = {
            (a, b): z.set_index("tick").sort_index()
            for (a, b), z in q.groupby(["arm", "clock"])
        }
        for (base, clock), (test, view) in [
            (("plain", "raw"), (name, stage))
            for name, stage in [
                ("trim", "raw"),
                ("whole", "raw"),
                ("plain", "h264"),
                ("trim", "h264"),
            ]
        ]:
            if (test, view) not in arms:
                continue
            a, b = arms[base, clock], arms[test, view]
            if (
                not a.index.is_unique
                or not b.index.is_unique
                or not a.index.equals(b.index)
            ):
                raise ValueError("Unmatched comparison grid")
            for clip, left in a.groupby("clip"):
                right = b.loc[left.index]
                delta = np.hypot(left.cb - right.cb, left.cr - right.cr)
                yield {
                    "key": k,
                    "area": area,
                    "base": base,
                    "test": test,
                    "clock": view,
                    "clip": clip,
                    "n": len(left),
                    "start": left.index.min(),
                    "chroma_med": delta.median(),
                    "chroma95": delta.quantile(0.95),
                    "luma_med": (left.y - right.y).abs().median(),
                    "luma95": (left.y - right.y).abs().quantile(0.95),
                    "peak_left": left.green.max(),
                    "peak_right": right.green.max(),
                    "hit_only_right": int(
                        ((left.green <= 0.005) & (right.green > 0.005)).sum()
                    ),
                    "hit_only_left": int(
                        ((right.green <= 0.005) & (left.green > 0.005)).sum()
                    ),
                }


def monitor(archive, tables):
    """Secondary inspection of the archived JPEG, not a byte-exact raw replay."""
    from PIL import Image

    from .follow_regions import measures

    old = pd.read_csv(tables.parent / "chroma_areas.csv")
    old = old.query(
        "trial=='long' & key=='call10' & pp==.5 & period=='later' & band=='green' & area=='all'"
    ).set_index("arm")
    frame = archive / "chromalong" / "call10.jpg"
    digest = hashlib.sha256(frame.read_bytes()).hexdigest()
    sheet = np.asarray(Image.open(frame).convert("RGB"))
    if sheet.shape != (1152, 1536, 3):
        raise ValueError("Unexpected contact sheet")
    tiles = (
        sheet.reshape(3, 384, 3, 512, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(9, 384, 512, 3)
    )
    box = dict(measures(tiles, "call10"))
    y, x = np.mgrid[2:384:4, 2:512:4]
    # Includes some background near the monitor, confirmed visually.
    area = (y < 134) & (x >= 350)
    for i, pivot in enumerate("wcd"):
        for j, arm in enumerate("wcd"):
            k = i * 3 + j
            z = tiles[k, 2::4, 2::4].astype(np.int16)
            mask = (z[..., 1] >= 192) & ((z[..., 1] - z[..., 0]) >= 96)
            share = (mask & area).sum() / mask.sum() if mask.any() else np.nan
            if arm == pivot and abs(mask.mean() - old.at[pivot, "peak"]) > 0.002:
                raise ValueError("Peak disagrees with saved thumbnail")
            yield {
                "source": digest,
                "peak_of": pivot,
                "arm": arm,
                "tick": int(old.at[pivot, "at"]),
                "full": mask.mean(),
                "center": box["center"][k, -1],
                "cheek": box["cheek"][k, -1],
                "monitor_share": share,
            }


def main():
    p = argparse.ArgumentParser()
    for key in ["archive", "root", "out"]:
        p.add_argument(key, type=Path)
    p.add_argument("pairs", nargs="+", help="render:scored")
    a = p.parse_args()
    checks = []
    frames = []
    for name in a.pairs:
        job, reader = name.split(":")
        checks.extend(validate(job, a.archive, a.root))
        frames.extend(read(a.root, reader))
    samples = pd.concat(frames, ignore_index=True)
    report = pd.DataFrame(stats(samples))
    matches = pd.DataFrame(controls(samples))
    for key, data in [
        ("color_verify", pd.DataFrame(checks)),
        ("color_regions", report),
        ("color_match", matches),
        ("monitor", pd.DataFrame(monitor(a.archive, a.out))),
    ]:
        data.to_csv(a.out / (key + ".csv"), index=False, float_format="%.7g")
    print(pd.DataFrame(checks).to_string(index=False))
    print(
        report.query("clock=='raw' and area=='all'")[
            ["folder", "arm", "start", "n", "ticks", "longest", "first", "peak"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
