"""Rebuild cache costs from the private ledgers and reject incomplete pairings."""

import numpy as np
import pandas as pd


def _pairs(frame, methods, keys):
    if frame.duplicated([*keys, "method"]).any():
        raise ValueError("Duplicate cache arm")
    groups = frame.groupby(keys)
    if set(frame.method) != methods or groups.size().min() != len(methods):
        raise ValueError("Missing cache arm")
    return groups


def projection(folder, read):
    history = read(folder, "arms.jsonl", "runs")
    clips = read(folder, "clips.jsonl", "runs")
    costs = []
    for label, row in zip(history, clips, strict=True):
        if any(label[k] != row[k] for k in ("key", "shift", "method")):
            raise ValueError("Text cache label mismatch")
        if [False, True, True, False][label["arm"]] != label["cached"]:
            raise ValueError("Expected ABBA order")
        costs.append(
            {
                "key": row["key"],
                "shift": row["shift"],
                "mode": row["method"],
                "method": "on" if label["cached"] else "off",
                "rgb": row["full_sha"],
                "rng": row["noise_sha"],
                "mib": label["bytes"] / 2**20,
                "ms": np.mean(row["ms"]),
            }
        )
    data = pd.DataFrame(costs)
    pairs = _pairs(data, {"on", "off"}, ["key", "shift", "mode"])
    if pairs[["rgb", "rng"]].nunique().max().max() != 1:
        raise ValueError("Projection cache changed RGB or noise")
    for mode, d in data.groupby("mode"):
        p = d.pivot(index=["key", "shift"], columns="method", values="ms")
        yield {
            "experiment": "prompt",
            "variant": mode,
            "n": len(p),
            "retained_mib": d.mib.max(),
            "normal_ms": p.off.mean(),
            "cached_ms": p.on.mean(),
            "saved_ms": (p.off - p.on).mean(),
            "identical": len(p),
        }


def branching(folder, read):
    entries = pd.DataFrame(read(folder, "proof.jsonl", "branches"))
    fields = ["different_future", "identical_prefix", "same_state", "same_suffix"]
    if (
        not entries[fields].eq(True).all().all()
        or (entries.idle_sha == entries.speech_sha).any()
    ):
        raise ValueError("A branch invariant failed")
    entries["method"] = np.where(
        entries.strict, "strict", "working"
    ) + entries.look.astype(str)
    _pairs(entries, {"strict7", "working7", "working3", "working0"}, ["key"])
    for mode, d in entries.groupby("method"):
        yield {
            "experiment": "restore",
            "variant": mode,
            "n": len(d),
            "retained_mib": d.state_bytes.max() / 2**20,
            "kv_mib": d.kv_bytes.max() / 2**20,
            "restore_ms": d.restore_ms.median(),
            "front_ms": d.prefix_ms.median(),
            "back_ms": d.suffix_ms.median(),
            "identical": len(d),
        }


def preparing(folder, read):
    entries = pd.DataFrame(read(folder, "prefill.jsonl"))
    pairs = _pairs(entries, {"working", "inline", "prefetch"}, ["key", "context"])
    if pairs.noise.nunique().max() != 1:
        raise ValueError("Mismatched prefill noise")
    strict = entries[entries.method != "working"]
    if (
        strict.groupby(["key", "context"])[["prefix", "suffix"]].nunique().max().max()
        != 1
    ):
        raise ValueError("Prefill changed strict history output")
    for mode, d in entries.groupby("method"):
        yield {
            "experiment": "prefill",
            "variant": mode,
            "n": len(d),
            "retained_mib": d.retained.max() / 2**20,
            "setup_ms": d.prefill_ms.median(),
            "front_ms": d.prefix_ms.median(),
            "back_ms": d.suffix_ms.median(),
            "total_ms": d.total_ms.median(),
            "identical": len(d) if mode == "prefetch" else None,
            "restored": 2 * d.abort_at.notna().sum(),
        }


def costs(root, runs):
    from .analyze import rows

    values = []
    for job in runs:
        folder = root / job
        if (folder / "arms.jsonl").exists():
            values.extend(projection(folder, rows))
        elif (folder / "prefill.jsonl").exists():
            import json

            info = json.loads((folder / "complete.json").read_text())
            records = list(preparing(folder, rows))
            if (
                any(r["n"] != info["pairs"] for r in records)
                or sum(r["restored"] for r in records) != info["abort_checks"]
            ):
                raise ValueError("Missing prefill or abort trial")
            values.extend(records)
        else:
            values.extend(branching(folder, rows))
    return pd.DataFrame(values)
