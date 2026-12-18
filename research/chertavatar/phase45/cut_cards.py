"""Check each local sheet and inject one matched aperture track per portrait."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from .cut_contact import sample_keys


def exposure(src, name):
    out = {}
    with src.open(newline="", encoding="utf-8") as stream:
        for t in csv.DictReader(stream):
            label = t["method"]
            if (
                t["id"] == name
                and t["mirror"] == "0"
                and (label, t["cut"])
                in {("full", "0"), ("heard", "305"), ("recode", "305")}
            ):
                x = float(t["gape"])
                points = out.setdefault(label, [])
                if int(t["tick"]) != len(points):
                    raise ValueError("Missing frame")
                points.append(round(x, 4) if math.isfinite(x) else None)
    curves = [out[label] for label in ("full", "recode", "heard")]
    if any(len(v) != 32 for v in curves):
        raise ValueError("Incomplete tracks")
    return curves


def build(root, frame_dir, scores):
    folder = root / frame_dir
    desc = json.loads((folder / "complete.json").read_text())
    meta = json.loads((root / scores / "complete.json").read_text())
    panels = desc["panels"]
    if desc["source"] != meta["source"] or [t["name"] for t in panels] != list(
        sample_keys()
    ):
        raise ValueError("Provenance mismatch")
    for t in panels:
        refs = t.pop("files")
        if len(refs) != 5:
            raise ValueError("Five sheets required")
        t["urls"] = []
        for i, item in enumerate(refs):
            n = f"{t['name']}-{i}.webp"
            path = folder / n
            if (
                item["name"] != n
                or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha"]
            ):
                raise ValueError("Image mismatch")
            t["urls"].append(path.relative_to(root).as_posix())
        t["tracks"] = exposure(root / scores / "tracks.csv", t["name"])
    return panels


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("frames")
    p.add_argument("scores")
    a = p.parse_args()
    rows = build(a.root, a.frames, a.scores)
    template = Path(__file__).with_name("interrupt.html").read_text(encoding="utf-8")
    payload = json.dumps(rows, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    if template.count("/*PANELS*/") != 1:
        raise ValueError("Missing layout")
    (a.root / "cuts.html").write_text(
        template.replace("/*PANELS*/", payload), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
