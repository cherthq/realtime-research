"""Reconcile revision logs, exit markers and completed data. Keep failures visible."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shlex
from pathlib import Path
from statistics import median


def metrics(root):
    path = root / "complete.json"
    if not path.exists():
        return {}
    r = json.loads(path.read_text())
    fields = {
        k: r[k]
        for k in (
            "peak",
            "reserved",
            "samples",
            "exact",
            "rows",
            "count",
            "replay",
            "eager",
            "turns",
            "ticks",
            "verified",
            "frozen",
        )
        if k in r and isinstance(r[k], (int, float))
    }
    if (root / "blocks.jsonl").exists():
        rows = [json.loads(x) for x in (root / "blocks.jsonl").read_text().splitlines()]
        for arm in sorted(
            {x.get("method") for x in rows if "method" in x and "ms" in x}
        ):
            a = [x["ms"] for x in rows if x["method"] == arm]
            fields[arm] = round(median(a), 3)
    return fields


def entry(out, log):
    log = Path(log)
    lines = log.read_text().splitlines()
    if not lines or not re.match(r"^[0-9a-f]{7,40} (cpu|torch|gpu|iqa) ", lines[0]):
        raise ValueError("Expected capture revision and command")
    commit, kind, job, task, *args = shlex.split(lines[0])
    if job != log.stem:
        raise ValueError(job)
    marker = out / (job + ".exit")
    rc = int(marker.read_text()) if marker.exists() else None
    if rc is None:
        status = "open"
    elif rc == 0:
        if not (out / job / "complete.json").exists():
            raise ValueError(job)
        status = "complete"
    elif any("OutOfMemoryError" in x for x in lines):
        status = "oom"
    elif any("Thermal counters changed" in x for x in lines):
        status = "thermal"
    elif rc == 124:
        status = "timeout"
    else:
        status = "failed"
    return {
        "job": job,
        "revision": commit,
        "kind": kind,
        "task": task,
        "arguments": shlex.join(args),
        "exit": rc,
        "status": status,
        "values": json.dumps(
            metrics(out / job) if rc == 0 else {}, sort_keys=True, separators=(",", ":")
        ),
    }


def collect(logs, out):
    for path in sorted(logs.glob("*.log"), key=lambda x: x.stat().st_ctime_ns):
        yield entry(out, path)


def relative(record, base):
    """Substitute the private workspace root only for tabular publication."""
    args = []
    for item in shlex.split(record["arguments"]):
        if Path(item).is_absolute():
            item = "REPO/" + Path(item).relative_to(base).as_posix()
        args.append(item)
    return {**record, "arguments": shlex.join(args)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--relative-to", type=Path)
    a = ap.parse_args()
    rows = list(collect(a.directory / "logs", a.directory / "out"))
    if a.relative_to:
        rows = [relative(v, a.relative_to) for v in rows]
    with a.output.open("w", newline="") as fp:
        w = csv.DictWriter(
            fp, fieldnames=list(rows[0]), dialect="excel-tab", lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
