"""Paired Phase 1 measurements. Inputs and generated clips remain private."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TH = 0.08
KEY = ["panel", "key", "portrait", "seed", "shift", "edit"]


def crossing(g, ticks):
    hits = ticks[g[ticks] > TH]
    return hits[0] if len(hits) else np.nan


def timing(r, keep):
    g = np.array(r["gaps"], float)
    ref = np.array(r["reference"], float)
    a, b = np.rint(np.array(r["pause"]) * 25).astype(int)
    k = r["cut"]
    offset = r["offset"]

    def part(first, stop):
        return keep[(keep >= first) & (keep < stop)]

    t = part(k - 9, b + 13)
    y = crossing(g, t)
    x = crossing(ref, t)
    post = part(b, b + 10)
    pause = part(a + 3, k)
    shut = part(a, b)
    closed = shut[(g[shut] <= TH) & (g[shut + 1] <= TH)]
    edge = int(y == t[0])
    return {
        "ref": x + offset,
        "opening": y + offset,
        "phase": (b + offset) % 32,
        "signed": 40 * (y - x),
        "absolute": 40 * abs(y - x),
        "boundary": float((offset + y) % 32 == 0)
        if np.isfinite(y) and not edge
        else np.nan,
        "edge": edge,
        "miss": int(np.isnan(y)),
        "ref_edge": int(x == t[0]),
        "detected": int(not edge and np.isfinite(y)),
        "missing": np.isnan(g[keep]).sum(),
        "pause_mae": np.nanmean(abs(g[pause] - ref[pause])),
        "false_open": ((g[pause] > TH) & (ref[pause] <= TH)).sum(),
        "quiet_n": (ref[pause] <= TH).sum(),
        "closure_ms": 40 * (closed[0] - a) if len(closed) else np.nan,
        "no_closure": int(not len(closed)),
        "excursion": np.nanmax(g[post]) - np.nanmin(g[post]),
        "word_mae": np.nanmean(abs(g[post] - ref[post])),
        "missed_active": ((g[post] <= TH) & (ref[post] > TH)).sum(),
    }


def median(x):
    return x.median() if x.notna().any() else np.nan


def movement(r):
    rows = []
    prev = last = last_eye = None
    for t, eye, iris, flow in r["motion"]:
        if prev is not None:
            dt = t - prev
            l, rt, h, bg = [np.array(v if v else (np.nan, np.nan)) / dt for v in flow]
            iris_speed = np.nan
            if iris and last and eye > 0.14 and last_eye > 0.14:
                iris_speed = np.linalg.norm(np.subtract(iris, last)) / dt
            rows.append(
                [
                    t,
                    np.linalg.norm(h - bg),
                    np.linalg.norm((l + rt) / 2 - bg),
                    np.linalg.norm(bg),
                    eye,
                    iris_speed,
                ]
            )
        prev, last, last_eye = t, iris, eye
    return pd.DataFrame(
        rows, columns=["tick", "head", "shoulder", "background", "eye", "iris"]
    ).set_index("tick")


def describe(r, j):
    ticks = np.arange(len(r["gaps"]))
    info = {k: r[k] for k in KEY + ["method", "digest", "stress", "offset"]}
    g = np.array(r["gaps"], float)
    if r["panel"] == "edited":
        end = {"stop": 13, "backchannel": 14}.get(r["edit"])
        if end or r["edit"] == "silence":
            info["quiet_open"] = int((g[end or 0 :] > TH).sum())
        if r["edit"] == "restart":
            info["restart_peak"] = np.max(g[16:26])
        if r["edit"] == "speech":
            info["speech_open"] = int((g > TH).sum())
        if end:
            closed = np.flatnonzero((g[end:-1] <= TH) & (g[end + 1 :] <= TH))
            info["closure_ms"] = 40 * closed[0] if len(closed) else np.nan
        if r["edit"] == "backchannel":
            info["pulse_peak"] = np.max(g[8:14])
        return info
    info.update(timing(r, ticks))
    capped = ticks[(89 + r["offset"] + ticks) % 25 != 24]
    m = timing(r, capped)
    info.update(
        {k + "_24": m[k] for k in ("absolute", "signed", "edge", "miss", "excursion")}
    )
    v, base = movement(r), movement(j)
    a, b = np.rint(np.array(r["pause"]) * 25).astype(int)
    band = v.loc[a - 4 : b + 17]
    for col in ["head", "shoulder", "background", "eye", "iris"]:
        info[col] = median(band[col])
        info[col + "_n"] = band[col].count()
        info[col + "_delta"] = median((band[col] - base.loc[band.index, col]).abs())
    # A short eyelid closure proxy, not a certified blink.
    closed = band.eye < 0.14
    info["dips"] = int((closed & ~closed.shift(fill_value=True)).sum())
    info["eye_min"] = band.eye.min()
    jumps = []
    for c in ["head", "shoulder"]:
        vals = v[c]
        for t in band.index:
            if (t + r["offset"]) % 8:
                continue
            med = median(vals[(abs(vals.index - t) <= 6) & (vals.index != t)])
            if vals[t] > 2 * med and vals[t] > base.loc[t, c] + 1:
                jumps.append((vals[t] - base.loc[t, c], t))
    info["jumps"] = len(jumps)
    info["worst_delta"], info["jump_at"] = max(jumps, default=(0, None))
    info["same"] = int(r["digest"] == j["digest"])
    return info


def read(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def reduce(rows):
    groups = {}
    for r in rows:
        r.setdefault("panel", "stress-sweep" if r["stress"] else "sweep")
        r.setdefault("edit", "")
        g = groups.setdefault(tuple(r[k] for k in KEY), {})
        assert r["method"] not in g
        g[r["method"]] = r
    out = []
    for g in groups.values():
        if "joint" not in g:
            raise ValueError("Missing paired control")
        for r in g.values():
            v = describe(r, g["joint"])
            if r["panel"] != "edited":
                v["loss"] = int(v["excursion"] < 0.8 * out_joint(g, ticks=True))
                v["loss_24"] = int(v["excursion_24"] < 0.8 * out_joint(g, ticks=False))
            out.append(v)
    return pd.DataFrame(out)


def out_joint(group, ticks):
    j = group["joint"]
    b = round(j["pause"][1] * 25)
    t = np.arange(b, b + 10)
    if not ticks:
        t = t[(89 + j["offset"] + t) % 25 != 24]
    return np.ptp(np.array(j["gaps"], float)[t])


def summary(df):
    rows = []
    for (panel, method), g in df[df.panel != "edited"].groupby(["panel", "method"]):
        d = g[g.detected == 1]
        rows.append(
            dict(
                panel=panel,
                method=method,
                n=len(g),
                same=g.same.sum(),
                edge=g.edge.sum(),
                miss=g.miss.sum(),
                exact_boundary=g.boundary.sum(),
                known=len(d),
                signed=g.signed.median(),
                mae50=g.absolute.median(),
                mae95=g.absolute.quantile(0.95),
                known50=d.absolute.median(),
                capped50=g.absolute_24.median(),
                loss=g.loss.sum(),
                loss24=g.loss_24.sum(),
                pause=g.pause_mae.mean(),
                false=g.false_open.sum(),
                quiet=g.quiet_n.sum(),
                closed=g.closure_ms.median(),
                unclosed=g.no_closure.sum(),
                missed_active=g.missed_active.sum(),
                jumps=g.jumps.sum(),
                **{
                    k: median(g[k])
                    for k in (
                        "head",
                        "shoulder",
                        "background",
                        "iris",
                        "eye",
                        "head_delta",
                        "shoulder_delta",
                        "background_delta",
                        "iris_delta",
                        "eye_delta",
                    )
                },
                dips=g.dips.sum(),
            )
        )
    return pd.DataFrame(rows)


def plot(df, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        2, 3, figsize=(13, 6), sharex=True, sharey=True, layout="constrained"
    )
    for row, p in zip(axes, ["call07", "call02"], strict=True):
        for ax, m in zip(row, ["joint", "prior", "middle"], strict=True):
            s = df[
                (df.panel == "sweep") & (df.portrait == p) & (df.method == m)
            ].sort_values("shift")
            ax.plot(s.ref, s.ref, color="#7b8490", ls="--", label="Recorded")
            for edge, style, name in [(0, "o", "Generated"), (1, "v", "Already open")]:
                v = s[s.edge == edge]
                ax.scatter(
                    v.ref,
                    v.opening,
                    s=25,
                    c="#08766e" if not edge else "#c45522",
                    marker=style,
                    label=name,
                )
            for v in [96, 128]:
                ax.axhline(v, color="#9e98bf", lw=1, alpha=0.8)
            ax.set_title(
                p
                + "  /  "
                + {
                    "joint": "Unchanged",
                    "prior": "Known restart, prior block",
                    "middle": "Audio-driven, layers 16 to 31",
                }[m],
                loc="left",
                fontsize=11,
            )
            ax.grid(alpha=0.12)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_yticks([88, 96, 104, 112, 120, 128, 136])
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.supxlabel("Recorded opening on renderer clock (ticks of 40 ms)")
    fig.supylabel("Generated opening (ticks)")
    fig.suptitle(
        "One recording shifted through 32 positions   /   horizontal lines mark block boundaries",
        fontsize=13,
    )
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main(root):
    src = read(root / "sweep-sc/metrics.jsonl")
    assert len(src) == 176 and sum(bool(d["verified"]) for d in src) == 2
    ctl = read(root / "control-sc/metrics.jsonl")
    design = json.loads((root / "control/design.json").read_text())
    assert len(ctl) == 353
    assert len({(r["key"], r["shift"], r["method"]) for r in src}) == 176
    for stress in (True, False):
        for who in ("call02", "call07"):
            for method in ("joint", "prior"):
                sample = [
                    d
                    for d in src
                    if d["stress"] == stress
                    and d["portrait"] == who
                    and d["method"] == method
                ]
                assert {r["shift"] for r in sample} == (
                    {0, 8, 16, 24} if stress else set(range(32))
                )
    for panel, count in (
        ("core", 8),
        ("stress", 6),
        ("seed", 4),
        ("portrait", 4),
        ("edited", 5),
    ):
        for method in (
            design["arms"] if panel != "edited" else ["joint", "local", "ramp", "face"]
        ):
            assert (
                sum(d["panel"] == panel and d["method"] == method for d in ctl) == count
            )
    assert sum(d["method"] == "zero" for d in ctl) == 3
    ref = {(d["key"], d["shift"]): d["digest"] for d in src if d["method"] == "joint"}
    for r in ctl:
        if r["panel"] in ("core", "stress") and r["method"] in ("joint", "zero"):
            assert r["digest"] == ref[r["key"], r["shift"]]
    for job in ["control", "confirm"]:
        p = read(root / job / "prefix.jsonl")
        assert len(p) == 10 and len({(v["kind"], v["stride"]) for v in p}) == 10
        assert all(
            v["ids"][0] == v["ids"][1]
            and v["cutoff"] == v["stride"] + 7
            and v["suffix_changed"]
            for v in p
        )
    conf = read(root / "confirm-sc/metrics.jsonl")
    assert len(conf) == 61 and all(r["method"] == "middle" for r in conf)
    assert sum(r["panel"] == "edited" for r in conf) == 5
    # Reuse the original eight candidates for the phase plot. Never pool them twice.
    middle = [
        dict(r, panel="sweep")
        for r in ctl + conf
        if r["method"] == "middle" and r["panel"] in ("core", "confirm")
    ]
    for who in ("call02", "call07"):
        assert sorted(r["shift"] for r in middle if r["portrait"] == who) == list(
            range(32)
        )
    df = reduce(src + ctl + middle + [r for r in conf if r["panel"] == "edited"])
    assert len(df) == 598
    df.to_csv(root / "pairs.csv", index=False)
    joint = {
        (r["portrait"], r["shift"]): r
        for r in src
        if r["method"] == "joint" and not r["stress"]
    }
    cost = []
    for r in conf:
        if r["panel"] != "confirm":
            continue
        pair = joint[r["portrait"], r["shift"]]
        start = r["block"] // 32 - 1
        for i, (profile, act) in enumerate(r["actions"]):
            if i >= start and profile != "quiet" and act:
                cost.append(
                    [
                        r["portrait"],
                        r["shift"],
                        i * 32,
                        pair["ms"][i - start],
                        r["ms"][i],
                    ]
                )
    pd.DataFrame(
        cost, columns=["portrait", "shift", "block", "joint_ms", "middle_ms"]
    ).to_csv(root / "compute.csv", index=False)
    agg = summary(df)
    agg.to_csv(root / "summary.csv", index=False)
    plot(df, root / "timing.png")
    print(agg.iloc[:, :15].to_string(index=False))
    # Matched comparisons, excluding a pair if the crossing was already underway.
    clean = df[df.panel == "sweep"]
    tmp = clean.pivot(
        index=["portrait", "shift"], columns="method", values=["detected", "absolute"]
    )
    for m in ["prior", "middle"]:
        cols = ["joint", m]
        paired = tmp[tmp.detected[cols].min(axis=1) == 1]
        print("Observable pairs", len(paired), paired.absolute[cols].median().to_dict())
    for (method, portrait), sub in clean[clean.detected == 1].groupby(
        ["method", "portrait"]
    ):
        print(
            method, portrait, "ticks per tick", np.polyfit(sub.ref, sub.opening, 1)[0]
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
