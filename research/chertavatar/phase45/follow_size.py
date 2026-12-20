"""Add only the short decoder at 512 to the original four resolution repeats."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .intervals import write
from .replicate import SEEDS, assay
from .size_repeat import LABEL, PCM, apertures


def read(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def verify(raw, trial, index):
    old = json.loads((raw / "protocol.json").read_text())
    new = json.loads((trial / "protocol.json").read_text())
    if (
        old["pcm"] != PCM
        or old["seed"] != SEEDS[index - 1]
        or old["trim"]
        or not new["trim"]
    ):
        raise ValueError("Wrong decoder or mixture")
    if old | {"trim": True, "cool": new["cool"], "open_rest": new["open_rest"]} != new:
        raise ValueError("Renderer configuration changed")
    if read(raw / "guards.jsonl") != read(trial / "guards.jsonl"):
        raise ValueError("Wrong opening images")
    controls = read(raw / "blocks.jsonl")
    experiments = read(trial / "blocks.jsonl")
    if len(controls) != 192 or len(experiments) != 192:
        raise ValueError("Incomplete experiment")
    for a, b in zip(controls, experiments, strict=True):
        if any(a[k] != b[k] for k in ["portrait", "method", "i", "state"]):
            raise ValueError(("State drift", b["portrait"], b["i"]))
    return sum(a["sha"] == b["sha"] for a, b in zip(controls, experiments, strict=True))


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("trial")
    p.add_argument("index", type=int, choices=range(1, 5))
    a = p.parse_args()
    raw = Path(os.environ["OLD45"]) / f"rnd{a.index}s"
    trial = ROOT.parent / a.trial
    same = verify(raw, trial, a.index)
    # Use the original score reader, including its internal column name.
    # Analysis assigns physical resolutions from the verified protocol.
    (ROOT / "trial").symlink_to(trial, target_is_directory=True)
    with ThreadPoolExecutor(max_workers=2) as workers:
        result = [
            workers.submit(assay, ROOT, LABEL, "fast", face) for face in (True, False)
        ]
        for f in result:
            f.result()
    for key in ("movement", "behavior"):
        if json.loads((ROOT / key / "complete.json").read_text())["rows"] != 16:
            raise ValueError("Missing scores")
        (ROOT / f"{key}.csv").write_bytes((ROOT / key / f"{key}.csv").read_bytes())
    records = list(apertures(raw / "features", ROOT / "features"))
    fields = list(dict.fromkeys(k for row in records for k in row))
    write(ROOT / "apertures.csv", ({k: r.get(k) for k in fields} for r in records))
    (ROOT / "complete.json").write_text(
        json.dumps(
            {
                "source": trial.name,
                "index": a.index,
                "states": 192,
                "identical_framesets": same,
            }
        )
    )


if __name__ == "__main__":
    main()
