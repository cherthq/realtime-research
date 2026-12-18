"""Four new initializations, one renderer per launch. No raw video archive."""

import argparse
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .design import TRANSFER

SEEDS = (130363, 493103, 761887, 870983)
TREATMENTS = {
    "w": ("full4", "whole", 4, ["--serial"]),
    "s": ("split4", "fast", 4, ["--preflight", "--resident", "--defer"]),
    "u": ("baresplit", "fast", 2, ["--serial", "--defer", "--bare"]),
    "a": ("adaptsplit", "fast", 2, ["--serial", "--defer"]),
}


def recipe(index, treatment):
    if not 1 <= index <= len(SEEDS):
        raise ValueError("Unknown repeat")
    _, mode, steps, options = TREATMENTS[treatment]
    argv = [
        "--mixed",
        "--blocks",
        "24",
        "--portraits",
        ",".join(TRANSFER),
        "--save",
        "--steps",
        str(steps),
        "--modes",
        mode,
        "--cool",
        ".36",
        "--seed",
        str(SEEDS[index - 1]),
        *options,
    ]
    return argv


def assay(tmp, label, mode, face):
    def run(job, module, *args):
        subprocess.run(
            [
                "bash",
                str(Path(__file__).with_name("run.sh")),
                "cpu",
                job,
                module,
                *args,
            ],
            check=True,
            env={**os.environ, "CHERT_OUTPUT": str(tmp), "CHERT_LIMIT": "450"},
        )

    source = ["--arms", f"{label}:trial:{mode}", "--portraits", *TRANSFER]
    if face:
        run("features", "landmarks", "--mirror", "--processes", "5", *source)
        run("behavior", "behavior", "features", "--count-missing")
    else:
        run("motion", "vectors", "--jobs", "5", *source)
        run("movement", "movement", "motion")


def main():
    import fixed as f
    import torch

    from .baseline import arguments, main as render

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=int, choices=range(1, len(SEEDS) + 1))
    p.add_argument("renderer", choices=TREATMENTS)
    a = p.parse_args()
    label, mode, *_ = TREATMENTS[a.renderer]
    options = arguments().parse_args(recipe(a.index, a.renderer))
    dest = f.ROOT
    with TemporaryDirectory(dir=dest) as temp:
        tmp = Path(temp)
        trial = tmp / "trial"
        trial.mkdir()
        with patch.object(f, "ROOT", trial):
            render(options)
        torch.cuda.empty_cache()
        info = json.loads((trial / "complete.json").read_text())
        if info["samples"] != 24 * len(TRANSFER):
            raise ValueError("Incomplete movie")
        for name in ("guards.jsonl", "protocol.json", "blocks.jsonl"):
            shutil.copyfile(trial / name, dest / name)
        with ThreadPoolExecutor(max_workers=2) as pool:
            scores = [
                pool.submit(assay, tmp, label, mode, face) for face in (False, True)
            ]
            for result in scores:
                result.result()
        for name in ("movement", "behavior"):
            if json.loads((tmp / name / "complete.json").read_text())[
                "rows"
            ] != 2 * len(TRANSFER):
                raise ValueError("Analysis incomplete")
            shutil.copyfile(tmp / name / (name + ".csv"), dest / (name + ".csv"))
        # Retain numeric tracks on the private host for independent reanalysis.
        for name in ("motion", "features"):
            (tmp / name).rename(dest / name)
    f.write("complete.json", {**info, "repeat": a.index, "renderer": a.renderer})


if __name__ == "__main__":
    main()
