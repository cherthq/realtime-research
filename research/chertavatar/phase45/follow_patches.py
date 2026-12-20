"""Compare moving face probes using only exact, commonly tracked source ticks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .follow_cheeks import ARMS, RANGES, inventory
from .horizon import CYCLE, TICKS

COLUMNS = ["y", "cb", "cr", "green", "inner"]


def align(data, ticks):
    """Don't count a failed detection as a healthy or motionless sample."""
    valid = np.ones(len(ticks), dtype=bool)
    for key in ARMS:
        track = data[key]
        if not np.array_equal(track.index, ticks) or not track.ok.isin([0, 1]).all():
            raise ValueError("Wrong measurement clock")
        live = track.ok.eq(1).to_numpy()
        if (
            not np.isfinite(track.loc[live, COLUMNS].to_numpy()).all()
            or not track.loc[live, ["green", "inner"]]
            .apply(lambda c: c.between(0, 1))
            .all()
            .all()
        ):
            raise ValueError("Invalid moving patch")
        valid &= live
    return valid


def read(root, job):
    trial = root / job
    proof = json.loads((trial / "complete.json").read_text())
    if len(proof) != 6:
        raise ValueError("Wrong patch count")
    for who, arm, items in inventory(
        root, "wholecolor", "early04", "color04", "color09"
    ):
        (row,) = (r for r in proof if (r["portrait"], r["arm"]) == (who, arm))
        msg = b"".join(
            bytes.fromhex(q["sha"])
            for _, q in sorted(items.values(), key=lambda v: v[1]["i"])
        )
        if (
            row["blocks"] != len(items)
            or row["proof"] != hashlib.sha256(msg).hexdigest()
        ):
            raise ValueError("Mismatched input pixels")
        x = pd.read_csv(trial / f"{who}-{arm}.csv")
        if len(x) != len(items) * 64 or not x.mirror.isin([0, 1]).all():
            raise ValueError("Missing probe entry")
        for flip in [0, 1]:
            yield (who, arm, flip), x[x.mirror == flip].set_index("i").sort_index()


def chroma(seq, ref):
    return np.hypot(seq.cb - ref.cb, seq.cr - ref.cr)


def block_flags(root):
    """Keep every matched block, including negative controls, in the summary."""
    records = {}
    for who, arm, items in inventory(
        root, "wholecolor", "early04", "color04", "color09"
    ):
        for i, (_, rec) in items.items():
            r = records.setdefault((who, i), {"portrait": who, "block": i})
            r[arm + "_full"], r[arm + "_center"] = rec["green"]
            r[arm + "_hit"] = int(max(rec["green"]) > 0.005)
    result = pd.DataFrame(records.values())
    if len(result) != 204 or result.isna().any().any():
        raise ValueError("Incomplete rendering methods")
    return result


def inspect_onsets(root):
    """Verify the visual samples, distinct from the per-tick triggers."""
    folder = root / "onset01"
    proof = json.loads((folder / "complete.json").read_text())
    if {(d["portrait"], d["area"]) for d in proof} != {
        ("call04", "chair"),
        ("call04", "edge"),
        ("call09", "sleeve"),
    } or len(proof) != 3:
        raise ValueError("Missing onset crops")
    dense = json.loads((root / "scope01" / "complete.json").read_text())
    for d in proof:
        key = d["portrait"] + "-base"
        (record,) = (r for r in dense if r["name"] == key)
        if (
            record["proof"] != d["proof"]
            or hashlib.sha256((folder / d["file"]).read_bytes()).hexdigest() != d["sha"]
        ):
            raise ValueError("Onset crop source mismatch")
        src = pd.read_csv(root / "scope01" / (key + ".csv"))
        s = src[src.area == d["area"]].set_index("tick").green.sort_index()
        first = int(s[s > 0].index.min())
        trigger = int(s[s > s.iloc[:800].max() + 0.005].index.min())
        if (first, trigger) != (d["first_positive"], d["first_trigger"]) or not {
            first,
            trigger,
        }.issubset(d["ticks"]):
            raise ValueError("Crop events mismatch")
        yield {
            "portrait": d["portrait"],
            "area": d["area"],
            "first_positive": first,
            "trigger": trigger,
            "crops": len(d["ticks"]),
            "sha256": d["sha"],
        }


def summarize(rows, rule):
    for who, spans in RANGES.items():
        ticks = np.concatenate([np.arange(a * 32, b * 32) for a, b in spans])
        for flip in [0, 1]:
            arms = {m: rows[who, m, flip] for m in ARMS}
            ok = align(arms, ticks)
            warm = arms["plain"].loc[ticks[ok & (ticks < 800)], COLUMNS]
            if len(warm) == 0 or (rule == "separate" and len(warm) < 760):
                raise ValueError("Warm-up coverage below 95%")
            ref = warm.median()
            limits = warm[["green", "inner"]].max() + 0.005
            for a, b in spans:
                inside = (ticks >= 32 * a) & (ticks < 32 * b)
                match = ticks[inside & ok]
                if len(match) == 0:
                    raise ValueError("No matched pictures")
                whole = arms["whole"].loc[match]
                for method, table in arms.items():
                    t = table.loc[match]
                    d = (t.y - whole.y).abs()
                    c = chroma(t, whole)
                    yield {
                        "mask": rule,
                        "warm": len(warm),
                        "partial": int(t.partial.sum()) if rule != "complete" else 0,
                        "portrait": who,
                        "mirror": flip,
                        "arm": method,
                        "start": 32 * a,
                        "n": int(inside.sum()),
                        "valid": int(table.loc[inside].ok.sum()),
                        "paired": len(match),
                        "green_ticks": int(t.green.gt(limits.green).sum()),
                        "inner_ticks": int(t.inner.gt(limits.inner).sum()),
                        "peak_green": t.green.max(),
                        "peak_inner": t.inner.max(),
                        "half_light": int((t.y < ref.y / 2).sum()),
                        "y_med": t.y.median(),
                        "y_from_start": t.y.median() - ref.y,
                        "chroma_from_start": chroma(t, ref).median(),
                        "abs_light_med": d.median(),
                        "abs_light_p95": d.quantile(0.95),
                        "chroma_med": c.median(),
                        "chroma_p95": c.quantile(0.95),
                        "light_max": d.max(),
                        "light_tick": int(d.idxmax()),
                        "chroma_max": c.max(),
                        "chroma_tick": int(c.idxmax()),
                    }


def phase_differences(rows):
    """Describe matched changes against the same PCM tick in the first cycle.

    The cameras may see different expressions and pose. This is not an estimate
    of illumination with the subject held still.
    """
    period = CYCLE * TICKS
    for who, spans in RANGES.items():
        ticks = np.concatenate([np.arange(a * TICKS, b * TICKS) for a, b in spans])
        for flip in (0, 1):
            arms = {m: rows[who, m, flip] for m in ARMS}
            ok = align(arms, ticks)
            common = ticks[ok & ok[ticks % period]]
            for start, stop in [
                (period, period * 2),
                *[(a * TICKS, b * TICKS) for a, b in spans[1:]],
            ]:
                now = common[(common >= start) & (common < stop)]
                if not len(now):
                    raise ValueError("No paired phases")
                windows = {}
                for arm, x in arms.items():
                    values = x.loc[now, ["y", "cb", "cr"]].to_numpy()
                    initial = x.loc[now % period, ["y", "cb", "cr"]].to_numpy()
                    delta = values - initial
                    consecutive = np.diff(now) == 1
                    step = np.abs(np.diff(values[:, 0]))[consecutive]
                    seam = (now[1:][consecutive] % 16) == 0
                    windows[arm] = delta
                    yield {
                        "portrait": who,
                        "mirror": flip,
                        "arm": arm,
                        "start": start,
                        "n": stop - start,
                        "paired": len(now),
                        "within": int((~seam).sum()),
                        "seams": int(seam.sum()),
                        "light_shift": np.median(delta[:, 0]),
                        "light_abs": np.abs(delta[:, 0]).mean(),
                        "light_vs_whole": np.median(
                            delta[:, 0] - windows["whole"][:, 0]
                        ),
                        "chroma_shift": np.median(np.linalg.norm(delta[:, 1:], axis=1)),
                        "inside_p95": np.quantile(step[~seam], 0.95),
                        "seam_p95": np.quantile(step[seam], 0.95),
                    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("tables", type=Path)
    a = p.parse_args()
    strict = dict(read(a.root, "cheeks02"))
    relaxed = dict(read(a.root, "cheeks03"))
    cheeks = dict(read(a.root, "cheeks04"))
    for k, x in strict.items():
        y = relaxed[k]
        if (
            not x.index.equals(y.index)
            or not (x.ok.eq(1) == (y.ok.eq(1) & y.partial.eq(0))).all()
        ):
            raise ValueError("Visible outline does not reproduce complete outlines")
        mask = x.ok.eq(1)
        if not np.allclose(
            x.loc[mask, COLUMNS], y.loc[mask, COLUMNS], atol=1e-8, rtol=0
        ):
            raise ValueError("Measurement changed on an unchanged face mask")
        z = cheeks[k]
        valid = y.ok.eq(1)
        if (
            not y.index.equals(z.index)
            or not z.loc[valid, "ok"].eq(1).all()
            or not np.allclose(
                y.loc[valid, COLUMNS], z.loc[valid, COLUMNS], rtol=0, atol=1e-8
            )
        ):
            raise ValueError("Cheek support moved existing samples")
    rows = pd.DataFrame(
        [
            *summarize(strict, "complete"),
            *summarize(relaxed, "visible"),
            *summarize(cheeks, "separate"),
        ]
    )
    rows.to_csv(a.tables / "face_color.csv", index=False, float_format="%.9g")
    pd.DataFrame(phase_differences(cheeks)).to_csv(
        a.tables / "face_phase.csv", index=False, float_format="%.9g"
    )
    block_flags(a.root).to_csv(
        a.tables / "color_blocks.csv", index=False, float_format="%.9g"
    )
    pd.DataFrame(inspect_onsets(a.root)).to_csv(
        a.tables / "color_crops.csv", index=False
    )
    print(
        len(rows),
        "windows, minimum common coverage",
        (rows.paired / rows.n).groupby(rows["mask"]).min().to_dict(),
    )


if __name__ == "__main__":
    main()
