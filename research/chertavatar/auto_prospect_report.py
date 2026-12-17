"""Describe paired replays in display time. No quality or playout claim."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def lengths(mask):
    indices = np.flatnonzero(np.diff(np.r_[0, mask, 0]))
    return indices[1::2] - indices[::2]


def longest(mask):
    return max(lengths(mask), default=0)


def summarize(rows, start, resume, first):
    assert [r["i"] for r in rows] == list(range(start, resume + 10))
    t = np.concatenate([np.array(r["ticks"]) + (r["i"] - resume) * 32 for r in rows])
    assert np.all(np.diff(t) > 0)
    assert np.all((89 + resume * 32 + t) % 25 != 24)
    y = np.concatenate([r["luma"] for r in rows])
    g = np.concatenate([np.asarray(r["gaps"], dtype=float) for r in rows])
    assert t.shape == y.shape == g.shape
    silent = t < 0
    assert silent.sum() == round((resume - start) * 32 * 24 / 25)
    # Supplemental relative measurement for naturally dark scenes. No effect
    # on the prospective intervention. First 1.28 seconds are common to all arms.
    level = float(np.median(rows[0]["luma"]))
    relative = y[silent] < 0.5 * level
    valid = silent & np.isfinite(g)
    openings = valid & (g > 0.08)
    # The first active burst is the same in each playback. Keep raw speech measurements.
    burst = (t >= first) & (t < first + 21) & np.isfinite(g)
    opened = t[burst & (g > 0.08)]
    latency = [r["ms"] for r in rows]
    return {
        "who": rows[0]["who"],
        "arm": rows[0]["arm"],
        "alerts": sum(r["alarm"] for r in rows),
        "first_alert": next((r["i"] for r in rows if r["alarm"]), None),
        "min_y": round(y[silent].min(), 2),
        "initial": round(level, 2),
        "min_pct": round(100 * y[silent].min() / level, 2) if level > 0 else None,
        "below_half": int(relative.sum()),
        "longest_half": int(longest(relative)),
        "under32": int((y[silent] < 32).sum()),
        "under64": int((y[silent] < 64).sum()),
        "longest64": int(longest(y[silent] < 64)),
        "silent_n": int(silent.sum()),
        "valid": int(valid.sum()),
        "open": int(openings.sum()),
        "longest_open": int(longest(openings)),
        "open_runs_3plus": int((lengths(openings) >= 3).sum()),
        "open_016": int((valid & (g > 0.16)).sum()),
        "open_pct": round(100 * openings.sum() / valid.sum(), 2)
        if valid.any()
        else None,
        "last_400ms_open": int(openings[t >= -10].sum()),
        "burst_valid": int(burst.sum()),
        "burst_span": round(np.ptp(g[burst]), 4) if burst.sum() > 1 else None,
        "burst_peak": round(g[burst].max(), 4) if burst.any() else None,
        "burst_cross_ms": 40 * int(opened[0] - first) if len(opened) else None,
        "worst_seam": round(max(r["seam"] for r in rows), 2),
        "worst_within": round(max(r["within"] for r in rows), 2),
        "compute_p95_ms": round(np.percentile(latency, 95), 2),
        "over_budget": sum(v > 1280 for v in latency),
    }


def report(root, partial=False):
    job = root / "a14prospect"
    sc = root / "a14prospect-sc"
    runs = json.loads((job / "protocol.json").read_text())["runs"]
    data = [
        json.loads(line)
        for line in (sc / "tracks.jsonl").read_text().splitlines(keepends=True)
        if line.endswith("\n")
    ]
    if not partial:
        done = json.loads((job / "complete.json").read_text())["results"]
        assert sum(x["checked"] for x in done) == 520
        assert len(data) == sum(3 * (r[4] + 10 - r[3]) for r in runs)
        print("Renders", sum(x["passes"] for x in done))
        assert (sc / "complete.json").exists()
    summary = []
    plotted = []
    for who, _, _, start, resume in runs:
        if partial and not (sc / (who + ".json")).exists():
            continue
        first = json.loads((sc / (who + ".json")).read_text())["first_active_tick"]
        series = {
            arm: [r for r in data if r["who"] == who and r["arm"] == arm]
            for arm in ("control", "early", "stable")
        }
        for rows in series.values():
            record = summarize(rows, start, resume, first)
            same = True
            changes = 0
            for ctrl, r in zip(series["control"], rows, strict=True):
                if same:
                    assert ctrl["digest"] == r["digest"]
                changes += ctrl["digest"] != r["digest"]
                same &= not r["alarm"]
            record["different_blocks"] = changes
            summary.append(record)
            print(
                *(
                    record[k]
                    for k in (
                        "who",
                        "arm",
                        "alerts",
                        "min_y",
                        "under32",
                        "under64",
                        "open",
                        "valid",
                        "burst_span",
                        "burst_cross_ms",
                        "worst_seam",
                        "different_blocks",
                    )
                )
            )
        plotted.append((who, start, resume, series))
    if summary:
        with (sc / ("partial.csv" if partial else "results.csv")).open(
            "w", newline=""
        ) as fp:
            writer = csv.DictWriter(fp, fieldnames=summary[0].keys())
            writer.writeheader()
            writer.writerows(summary)
    if not partial:
        draw(plotted, sc / "replay.png")
    return summary


def draw(plotted, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    colors = ["#b84c21", "#5363a5", "#007b68"]
    for ax, (who, start, resume, series) in zip(axes.flat, plotted, strict=True):
        end = (resume - start) * 1.28
        ax.axhspan(
            0,
            np.median(series["control"][0]["luma"]) * 0.5,
            color="#f9e5df",
            alpha=0.75,
        )
        ax.axvspan(end, end + 12.8, color="#ebeff6")
        for color, (name, rows) in zip(colors, series.items(), strict=True):
            ts = (
                np.concatenate(
                    [np.array(r["ticks"]) + (r["i"] - start) * 32 for r in rows]
                )
                / 25
            )
            y = np.concatenate([r["luma"] for r in rows])
            ax.plot(ts, y, label=name, color=color, lw=1.5)
            for r in rows:
                if r["alarm"]:
                    ax.scatter(
                        (r["i"] - start + 1) * 1.28,
                        r["luma"][-1],
                        s=12,
                        color=color,
                        zorder=4,
                    )
        same = all(
            len({r["digest"] for r in rows}) == 1
            for rows in zip(*series.values(), strict=True)
        )
        title = {"call07": "Rejected variant", "call02": "Original failure"}.get(
            who, "New silence trial"
        )
        ax.set_title(
            f"{who}   /   {title}" + ("   /   identical" if same else ""), loc="left"
        )
        ax.set_ylim(0, 185)
        ax.set_xlim(0, end + 12.8)
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel("Mean brightness (0–255)")
        ax.set_xlabel("Seconds from start of silence")
    axes[0, 0].legend(loc="lower left", ncol=3, frameon=False)
    fig.suptitle(
        "Dots mark alerts    /    Peach below half initial brightness    /    Blue after speech resumes",
        fontsize=14,
    )
    fig.savefig(path, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    report(args.root, args.partial)
