"""Did deferred submission move work, or actually reduce the time to an image?"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import tables
from .followup import verify_states

STAGES = (
    "audio_encode",
    "state_prepare",
    "denoise",
    "video_decode",
    "readback_and_history",
)


def residual(packet):
    parts = packet["front_stages"]
    if set(parts) != set(STAGES):
        raise ValueError("Unknown clock")
    return packet["front"] - sum(parts.values())


def study(root, before, after):
    pair = verify_states(root, before + ":fast", after + ":fast")
    spec = []
    traces = []
    metadata = []
    for job in (before, after):
        folder = root / job
        cfg = json.loads((folder / "protocol.json").read_text())
        seen = json.loads((folder / "complete.json").read_text())["stats"]
        spec.append(
            tuple(
                cfg.get(key, False)
                for key in (
                    "steps",
                    "trim",
                    "serial",
                    "width",
                    "height",
                    "packed",
                    "cool",
                    "preflight",
                    "defer",
                    "seed",
                    "pcm",
                )
            )
        )
        metadata.append(seen)
        observations = []
        for p in tables.lines(folder / "blocks.jsonl"):
            t = dict(
                portrait=p["portrait"],
                i=p["i"],
                front=p["front"],
                back=p["back"],
                ms=p["ms"],
                other=residual(p),
                **p["front_stages"],
            )
            observations.append(t)
        traces.append(
            pd.DataFrame(observations).set_index(["portrait", "i"]).sort_index()
        )
    early, late = metadata
    n = {"warm": 1, "late2": 2, "late1": 3}[early["transfer_policy"]]
    want = 576 * (4 - n)
    if (
        spec[0] != spec[1]
        or spec[0][0] != 4
        or any(
            early[k] != late[k] for k in ("cue_switches", "pinned_bytes", "text_bytes")
        )
        or early["checked"] != want
        or late["checked"] != want
        or late["transfer_policy"] != f"overlap{n}"
        or not late["armed"]
        or late["cue_switches"] != late["submissions"]
        or late["cue_switches"] <= 0
    ):
        raise ValueError("Prompt assignment or geometry differs")
    a, b = traces
    if not a.index.equals(b.index):
        raise ValueError("Missing comparison")
    exact = pair["n"] == pair["rgb"] == pair["state"]
    details = dict(
        **pair,
        heads=n,
        width=spec[0][3],
        packed=int(spec[0][5]),
        copies=late["submissions"],
        projections=late["checked"],
        pinned=late["pinned_bytes"] / 2**30,
        exact=int(exact),
    )
    for key in ("front", "ms", "other", "video_decode", "denoise"):
        x, y = a[key], b[key]
        details[key + "_earlier"] = np.median(x)
        details[key + "_later"] = np.median(y)
        details[key + "_saving"] = np.median(x - y)
    details.update(
        before95=a.front.quantile(0.95),
        after95=b.front.quantile(0.95),
        back95=b.back.quantile(0.95),
        earlier_late=int((a[["front", "back"]] > 640).sum().sum()),
        later_late=int((b[["front", "back"]] > 640).sum().sum()),
        worst=max(b.front.max(), b.back.max()),
        residual_drop=a.other.median() - b.other.median(),
    )
    details["transfer_ok"] = int(exact and details["residual_drop"] >= 10)
    details["size_ok"] = int(details["transfer_ok"] and not details["later_late"])
    merged = a.join(b, lsuffix="_a", rsuffix="_b", validate="one_to_one").reset_index()
    return details, merged.assign(test=after, ref=before)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("ids", nargs="+", help="specify each paired run with old=new")
    a = p.parse_args()
    results = []
    traces = []
    for item in a.ids:
        earlier, later = item.split("=")
        summary, pairs = study(a.root, earlier, later)
        results.append(summary)
        traces.append(pairs)
    summary = pd.DataFrame(results)
    if summary.test.duplicated().any():
        raise ValueError("Duplicate treatment")
    tables.save(a.dest / "staging.csv", summary)
    tables.save(a.dest / "staging_times.csv", pd.concat(traces, ignore_index=True))
    print(
        summary[
            [
                "test",
                "exact",
                "other_earlier",
                "other_later",
                "front_saving",
                "before95",
                "after95",
                "earlier_late",
                "later_late",
                "worst",
                "size_ok",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
