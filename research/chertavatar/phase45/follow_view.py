"""Build a local, offline explorer. Never copy the rendered page into git."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .follow_source import check_inputs
from .follow_tracks import PEOPLE, SEEDS, scales

COLS = ("whole", "0-0", "1-0", "0-1", "1-1")
STAGES = ["voice", "context", "slot", "render", "overhead", "hold", "queue", "leading"]


def movie(folder, name, digest):
    target = folder / name
    if target.parent.resolve() != folder.resolve() or target.suffix != ".mp4":
        raise ValueError("Expected local movie")
    if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Movie mismatch {name}")
    return f"{folder.name}/{name}"


def data(x):
    series = np.asarray(x, dtype=float)
    if not np.isfinite(series).all():
        raise ValueError("Bad samples")
    return (100 * series).round(3).tolist()


def faces(archive, root):
    ref = scales(archive)
    reel = root / "eyereel"
    checks = json.loads((reel / "complete.json").read_text())
    t = pd.concat(
        pd.read_csv(root / job / "tracks.csv") for job in ("faces01", "faceswhole01")
    )
    groups = t[t.flip == 0].groupby("name")
    out = {}
    for key in PEOPLE:
        seeds = []
        for sd in SEEDS:
            row = []
            for col in COLS:
                a = groups.get_group(f"{key}-{sd}-{col}").sort_values("i")
                if not np.array_equal(a.i, np.arange(96)) or not a.ok.eq(1).all():
                    raise ValueError("Incomplete landmarks")
                lid = (a[["left", "right"]].to_numpy() / ref[key, 0]).mean(axis=1)
                row.append({"lip": data(a.gape), "lid": data(lid)})
            seeds.append({"seed": sd, "tracks": row})
        out[key] = {"file": movie(reel, key + ".mp4", checks[key]), "rows": seeds}
    return out


def factorial(archive, root):
    """Use a single contact video per portrait so both crops share a clock."""
    directory = root / "film01"
    checks = json.loads((directory / "complete.json").read_text())
    pool = {
        (q["portrait"], q["anchor"], q["past"], q["seed"]): q
        for q in check_inputs(root)
    }
    scale = scales(archive)
    t = pd.read_csv(root / "factorface01" / "tracks.csv")
    track = t[t.flip == 0].groupby("name")
    out = {}
    for who in PEOPLE:
        items = []
        digest = hashlib.sha256()
        for triple in itertools.product(SEEDS, repeat=3):
            q = pool.pop((who, *triple))
            digest.update(bytes.fromhex(q["sha"]))
            a = track.get_group(q["name"]).sort_values("i")
            if not np.array_equal(a.i, np.arange(96)) or not a.ok.eq(1).all():
                raise ValueError("Unpaired factor video")
            lid = (a[["left", "right"]].to_numpy() / scale[who, 0]).mean(axis=1)
            items.append({"lip": data(a.gape), "lid": data(lid)})
        if digest.hexdigest() != checks[who]["input"]:
            raise ValueError("Source order mismatch")
        out[who] = {
            "file": movie(directory, who + ".mp4", checks[who]["sha"]),
            "tracks": items,
        }
    return out


def methods(root, key, start):
    folder = root / "methods01"
    (row,) = (
        r
        for r in json.loads((folder / "complete.json").read_text())
        if (r["portrait"], r["source"]) == (key, start)
    )
    short = key[-2:]
    offset = {"04": 270, "09": 195}[short]
    if row["lead"] != 16:
        raise ValueError("Missing matched context")
    tracks = []
    for (frames, regions, arm), expected in zip(
        [
            ("wholecolor", "regwhole", f"whole-{key}"),
            (f"color{short}", f"regions{short}", "plain"),
            (f"color{short}", f"regions{short}", "trim"),
        ],
        row["input_sha"],
        strict=True,
    ):
        grid = range(start - 1, start + 12)
        meta = (root / frames / "decodes.jsonl").read_text().splitlines()
        hashes = [
            q for q in map(json.loads, meta) if q["arm"] == arm and q["i"] in grid
        ]
        hashes.sort(key=lambda q: q["i"])
        if [q["i"] for q in hashes] != list(grid) or hashlib.sha256(
            b"".join(bytes.fromhex(q["sha"]) for q in hashes)
        ).hexdigest() != expected:
            raise ValueError("Method reel source mismatch")
        t = pd.read_csv(root / regions / f"{key}-{arm}-{offset}.csv").query(
            "clock=='raw'"
        )
        v = t.pivot(index="tick", columns="area", values="green").loc[
            start * 32 - 16 : start * 32 + 383
        ]
        if not t.arm.eq(arm).all() or not np.array_equal(
            v.index, np.arange(start * 32 - 16, start * 32 + 384)
        ):
            raise ValueError("Missing raw rendering path")
        tracks.append(
            {
                "green": data(v[["all", "center"]].max(axis=1)),
                "all": data(v["all"]),
                "center": data(v["center"]),
            }
        )
    return {"methodsFile": movie(folder, row["clip"], row["sha"]), "pathTracks": tracks}


def branches(root, parts=False):
    reel = root / ("pairs03" if parts else "pairs02")
    edges = pd.read_csv(
        root / ("seamplus" if parts else "seambase") / "transitions.csv"
    ).query("mirror==0 and ticks==1")
    jobs = json.loads((reel / "complete.json").read_text())
    out = []
    for job in jobs:
        key = job["portrait"]
        folder = root / {"early04": "earlyregions", "color09": "regions09"}[job["job"]]
        arms = []
        jumps = []
        if job["lead"] != 16 or np.shape(job["initial"]) != (2, 16, 2):
            raise ValueError("Missing common prefix")
        for c, arm in enumerate(job["arms"]):
            start = job["source" if c < 2 else "donor"]
            if parts:
                who, component, role, num = arm.split("-")
                if who != key or int(num) != job["source"]:
                    raise ValueError("Wrong component clip")
                t = pd.read_csv(root / "scope01" / f"{arm}.csv")
            else:
                component, role = "full", arm.split("-")[0]
                t = pd.read_csv(folder / f"{key}-{arm}-{start}.csv")
            if not t.arm.eq(arm).all() or not t.clock.eq("raw").all():
                raise ValueError("Wrong source")
            v = t.pivot(index="tick", columns="area", values="green")
            if not np.array_equal(v.index, np.arange(start * 32, start * 32 + 384)):
                raise ValueError("Wrong grid")
            clip = edges[
                (edges.portrait == key)
                & (edges.boundary == job["source"])
                & (edges.arm == role)
                & (edges.component == component)
            ]
            if (
                len(clip) != 1
                or not clip.valid.eq(1).all()
                or not clip.recipient.eq(start).all()
            ):
                raise ValueError("Unmatched head measurement")
            jumps.append(round(clip.head_px.iloc[0], 1))
            v = pd.concat(
                [
                    pd.DataFrame(job["initial"][c // 2], columns=["all", "center"]),
                    v[["all", "center"]],
                ]
            )
            arms.append(
                {
                    "green": data(v[["all", "center"]].max(axis=1)),
                    "all": data(v["all"]),
                    "center": data(v["center"]),
                }
            )
        out.append(
            {
                "file": movie(reel, job["clip"], job["sha"]),
                **({} if parts else methods(root, key, job["source"])),
                "portrait": key,
                "source": job["source"],
                "donor": job["donor"],
                "lead": job["lead"],
                "jump": jumps,
                "tracks": arms,
            }
        )
    if not parts:
        if len(out) != 3:
            raise ValueError("Missing release boundary")
        tests = branches(root, True)
        for x, y in zip(out, tests, strict=True):
            if any(x[col] != y[col] for col in ["portrait", "source", "donor", "lead"]):
                raise ValueError("Misaligned component comparison")
            x["parts"] = y
    return out


def timing(tables):
    t = (
        pd.read_csv(tables / "local_clock.csv")
        .query("job=='voiceslot' and mode=='base7'")
        .sort_values(["name", "phase"])
    )
    if len(t) != 24 or not np.allclose(t[STAGES].sum(axis=1), t.delay_ms, atol=0.05):
        raise ValueError("Unreconciled turn")
    r = pd.read_csv(tables / "slots.csv").query("stress=='normal' and extra_ms==0")
    timing = [
        {
            "name": q["name"],
            "phase": int(q["phase"]),
            "ms": round(q["delay_ms"]),
            "stages": [round(q[c], 2) for c in STAGES],
            "words": [round(q["annotated_lo"]), round(q["annotated_hi"])]
            if pd.notna(q["annotated_lo"])
            else None,
        }
        for q in t.to_dict(orient="records")
    ]
    return {
        "turns": timing,
        "wins": int(r.wins.sum()),
        "n": int(r.n.sum()),
        "median": int(t.delay_ms.median()),
        "p95": round(t.delay_ms.quantile(0.95)),
    }


def light(tables):
    frame = pd.read_csv(tables / "light_cycles.csv")
    cols = [f"p{i}" for i in range(32)]
    keys = ["arm", "clock", "portrait"]
    if (
        frame.duplicated([*keys, "seed"]).any()
        or not frame.groupby(keys).size().eq(4).all()
    ):
        raise ValueError("Unbalanced brightness study")
    out = []
    for (arm, clock, person), group in frame.groupby(keys):
        values = group[cols].median().to_numpy()
        if not np.isfinite(values).all() or set(group.seed) != set(SEEDS):
            raise ValueError("Invalid brightness observations")
        out.append(
            {
                "path": f"{arm}-{clock}",
                "portrait": person,
                "y": values.round(6).tolist(),
                "inside": float(group.inside_med.median()),
                "rank": 1 + int((values > values[0]).sum()),
            }
        )
    return out


def signed_profiles(tables):
    data = pd.read_csv(tables / "light_profiles.csv")
    events = pd.read_csv(tables / "light_returns.csv").query("event=='boundary'")
    rows = data.merge(events, on=["portrait", "probe", "arm", "seed"], validate="1:1")
    if len(rows) != len(data) or not rows.blocks.eq(rows.matched).all():
        raise ValueError("Unpaired brightness profiles")
    profiles = []
    for (arm, probe, who), g in rows.groupby(["arm", "probe", "portrait"]):
        mixed = arm == "short512"
        if (
            set(g.seed) != (set(SEEDS) if mixed else {0})
            or not g.back1.le(g.eligible).all()
        ):
            raise ValueError("Incomplete signed profile")
        curve = g[[f"p{i}" for i in range(32)]].median().to_numpy()
        if not np.isfinite(curve).all():
            raise ValueError("Missing luma level")
        profiles.append(
            {
                "path": f"{arm}-{probe}",
                "portrait": who,
                "delta": round(float(g.early_minus_late.median()), 5),
                "y": curve.round(6).tolist(),
                "count": int(g.blocks.sum()),
                "higher": int(g.brighter.sum()),
                "qualified": int(g.eligible.sum()),
                "returned": int(g.back1.sum()),
            }
        )
    return profiles


def sizes(tables):
    t = pd.read_csv(tables / "scales.csv")
    v = t.query("track in ['display','raw'] and metric in ['net8','net32','net64']")[
        ["track", "control", "test", "metric", "estimate", "low", "high", "pairs"]
    ]
    if (
        len(v) != 18
        or not v.pairs.eq(32).all()
        or v.duplicated(["track", "control", "test", "metric"]).any()
    ):
        raise ValueError("Incomplete resolution panel")
    motion = pd.read_csv(tables / "size_tracks.csv")
    rows = v.round(5).to_dict(orient="records")
    for row in rows:
        pairs = motion[motion.track == row["track"]].pivot(
            index=["portrait", "seed"], columns="arm", values=row["metric"]
        )
        changes = np.log(pairs[row["test"]]) - np.log(pairs[row["control"]])
        grid = changes.unstack("seed")
        if (
            grid.shape != (8, 4)
            or set(grid.columns) != set(SEEDS)
            or not np.isfinite(grid).all().all()
        ):
            raise ValueError("Incomplete per-portrait resolution data")
        center = grid.median(axis=1)
        if not np.isclose(np.exp(center.median()), row["estimate"], atol=1e-5):
            raise ValueError("Wrong motion summary")
        row["people"] = np.exp(center).round(5).to_dict()
    return rows


def main():
    p = argparse.ArgumentParser()
    for field in ("archive", "root", "tables"):
        p.add_argument(field, type=Path)
    p.add_argument(
        "--partial",
        action="store_true",
        help="Preview while collecting later measurements",
    )
    a = p.parse_args()
    if not a.root.resolve().is_relative_to(
        a.archive.resolve()
    ) or a.root.resolve().is_relative_to(a.tables.resolve()):
        raise ValueError("Keep media and private outputs under the local archive")
    records = {"faces": faces(a.archive, a.root), "timing": timing(a.tables)}
    records["grid"] = (
        {}
        if a.partial and not (a.root / "film01" / "complete.json").exists()
        else factorial(a.archive, a.root)
    )
    for name, fn, path, source in [
        ("light", light, a.tables / "light_cycles.csv", a.tables),
        ("profiles", signed_profiles, a.tables / "light_profiles.csv", a.tables),
        ("color", branches, a.root / "pairs02" / "complete.json", a.root),
        ("size", sizes, a.tables / "scales.csv", a.tables),
    ]:
        records[name] = [] if a.partial and not path.exists() else fn(source)
    if not a.partial and len(records["light"]) != 24:
        raise ValueError("Incomplete cycle study")
    if not a.partial and len(records["profiles"]) != 20:
        raise ValueError("Incomplete signed study")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    if template.count("__STUDY__") != 1:
        raise ValueError("Template mismatch")
    obj = json.dumps(
        records, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")
    (a.root / "index.html").write_text(
        template.replace("__STUDY__", obj), encoding="utf8"
    )
    print(
        "Verified face reels",
        len(records["faces"]),
        "color pairs",
        len(records["color"]),
        "size contrasts",
        len(records["size"]),
    )


if __name__ == "__main__":
    main()
