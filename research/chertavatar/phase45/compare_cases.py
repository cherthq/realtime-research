"""Build a private local viewer of matched public-case contact sheets."""

import argparse
import json
from pathlib import Path

from .fixtures import IDS
from .intervals import read
from .public_frames import markers


def set_of_cases(root, sheets):
    from PIL import Image

    source = root / sheets
    meta = json.loads((source / "complete.json").read_text())
    if meta["keys"] != list(IDS):
        raise ValueError("Missing cases")
    light = {key: {} for key in IDS}
    counts = {key: {} for key in IDS}
    arms = []
    for job in meta["jobs"]:
        mode = json.loads((root / job / "protocol.json").read_text())["method"]
        if (
            mode
            not in (
                "whole",
                "split",
                "few",
                "guard",
                "fixed",
                "waist",
                "layout",
                "offset",
            )
            or mode in arms
        ):
            raise ValueError("Invalid renderer")
        arms.append(mode)
        for r in read(root / ("body" + job) / "light.csv"):
            light[r["key"]].setdefault(mode, {})[int(r["t"])] = float(r["light"])
        for record in (root / job / "cases.jsonl").read_text().splitlines():
            d = json.loads(record)
            counts[d["key"]][mode] = [d["dark_ticks"], d["black_ticks"], d["frames"]]
    cases = []
    for key in IDS:
        m = markers(light[key])
        pos = sorted(m)
        with Image.open(source / (key + ".jpg")) as image:
            if image.size != (326 * len(pos), 70 + 271 * len(arms)):
                raise ValueError("Contact sheet shape mismatch")
        if (
            set(counts[key]) != set(arms)
            or len({r[2] for r in counts[key].values()}) != 1
            or any(
                len(x) != 3 or not 0 <= x[1] <= x[0] <= x[2]
                for x in counts[key].values()
            )
        ):
            raise ValueError("Mismatched media")
        cases.append(
            dict(
                key=key,
                counts=counts[key],
                markers=[dict(t=t, marks=m[t]) for t in pos],
                means=[
                    [round(light[key][method][t], 1) for t in pos] for method in arms
                ],
            )
        )
    return dict(arms=arms, cases=cases, src=sheets)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--camera", action="store_true")
    p.add_argument("--bands", action="store_true")
    a = p.parse_args()
    sets = [set_of_cases(a.root, "stills4")]
    if a.camera:
        sets.append(set_of_cases(a.root, "camstills"))
    if a.bands:
        if not a.camera:
            p.error("Include the camera series before adding layout")
        sets.append(set_of_cases(a.root, "bandstills"))
    template = (
        Path(__file__).with_name("compare_cases.html").read_text(encoding="utf-8")
    )
    if template.count("/*CASE_DATA*/") != 1:
        raise ValueError("Invalid template")
    payload = json.dumps(sets, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    html = template.replace("/*CASE_DATA*/", payload)
    (a.root / "cases.html").write_text(html, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
