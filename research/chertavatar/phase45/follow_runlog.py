"""Validate paired job receipts on the host. Publish digests and relative clocks only."""

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

CAP = {"B": 2700, "C": 2700, "D": 1800}
OPTIONS = re.compile(r"[a-zA-Z0-9_., -]+")
FIELDS = [
    "study",
    "job",
    "start_s",
    "elapsed_s",
    "limit_s",
    "exit",
    "runner",
    "args",
    "allocator",
    "thermal_checked",
    "complete_sha256",
    "protocol_sha256",
    "module_sha256",
]


def digest(p):
    if p.is_file():
        return hashlib.sha256(p.read_bytes()).hexdigest()
    return ""


def ledger(folder):
    events = {}
    with (folder / "logs" / "ledger.tsv").open(encoding="utf8", newline="") as f:
        for part, action, job, t, *rest in csv.reader(f, delimiter="\t"):
            if not re.fullmatch("[a-z0-9_]+", job) or part not in (*CAP, "CPU"):
                raise ValueError("Unexpected job")
            bucket = events.setdefault(job, {})
            if action in bucket or action not in {"start", "end"}:
                raise ValueError("Duplicate receipt")
            bucket[action] = (part, int(t), *rest)
    origin = min(e["start"][1] for e in events.values())
    for job, e in events.items():
        section, start, limit, kind, args = e["start"]
        if not OPTIONS.fullmatch(args) or not args.startswith(("follow_", "raster ")):
            raise ValueError("Unexpected command. Review manually.")
        if "end" not in e:
            raise ValueError("Unfinished " + job)
        section2, end, elapsed, code = e["end"]
        if (
            section != section2
            or end - start != int(elapsed)
            or not 0 <= end - start <= int(limit) + 12
        ):
            raise ValueError("Invalid duration for " + job)
        out = folder / "out" / job
        if int((folder / "out" / (job + ".exit")).read_text()) != int(code):
            raise ValueError("Unconfirmed exit code")
        receipt = digest(out / "complete.json")
        if (not int(code)) != bool(receipt):
            raise ValueError("Ambiguous result for " + job)
        pattern = "research/chertavatar/phase45/" + args.split()[0] + ".py"
        log = (folder / "logs" / (job + ".log")).read_text(errors="replace")
        match = re.findall(r"(?m)^([a-f0-9]{64})  " + re.escape(pattern) + "$", log)
        if not match and args.startswith("raster "):
            match = [digest(folder / pattern)]
        checked = allocator = ""
        if kind == "gpu":
            allocator = (out / "allocator.txt").read_text().strip()
            if receipt:
                data = json.loads((out / "complete.json").read_text())
                if data.get("counters") == {"SW": 0, "HW": 0}:
                    checked = "zero_delta"
                elif section == "D" and set(data.get("thermal", {})) == {"SW", "HW"}:
                    # baseline.main verifies the change before writing the result.
                    checked = "worker_verified"
                else:
                    raise ValueError("Unchecked thermal counters")
        yield dict(
            zip(
                FIELDS,
                [
                    section,
                    job,
                    start - origin,
                    int(elapsed),
                    int(limit),
                    int(code),
                    kind,
                    args,
                    allocator,
                    checked,
                    receipt,
                    digest(out / "protocol.json"),
                    match[0] if len(match) == 1 else "",
                ],
                strict=True,
            )
        )


def check(rows):
    totals = {k: 0 for k in CAP}
    names = set()
    end = 0
    for r in sorted(rows, key=lambda x: int(x["start_s"])):
        if r["job"] in names:
            raise ValueError("Duplicate job")
        names.add(r["job"])
        s = r["study"]
        if s == "CPU":
            if r["runner"] not in ("cpu", "torch"):
                raise ValueError("Wrong CPU recipe")
            continue
        if s not in CAP or r["runner"] != "gpu" or r["allocator"] != "expandable":
            raise ValueError("Unexpected GPU recipe")
        if int(r["start_s"]) < end:
            raise ValueError("Overlapping GPU reservations")
        end = int(r["start_s"]) + int(r["elapsed_s"])
        if int(r["elapsed_s"]) < 0 or int(r["limit_s"]) + totals[s] > CAP[s]:
            raise ValueError("Invalid budget")
        totals[s] += int(r["elapsed_s"])
        if totals[s] > CAP[s]:
            raise ValueError("Section exceeded limit")
        if int(r["exit"]) == 0 and r["thermal_checked"] not in (
            "zero_delta",
            "worker_verified",
        ):
            raise ValueError("Missing thermal check")
    return totals


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    rows = list(ledger(a.folder))
    print(check(rows), file=sys.stderr)
    with a.dest.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
