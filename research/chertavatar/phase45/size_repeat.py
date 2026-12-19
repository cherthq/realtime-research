"""Apply the original seed-study readers to a new 640 capture exactly once."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from .detail import material, scale, TRANSFER
from .replicate import SEEDS, assay
from .face_report import rms
from .intervals import write
from .pause_grid import motion, interior
from .sequence import signal

LABEL = "wide4"
PCM = "5cb6f68c0cf61a9d78c9405d09e9468c1c59091290bfd20b6595adb6a579e4df"


def settings(cfg, index):
    if not 1 <= index <= 4 or not (
        cfg["pcm"] == PCM
        and cfg["seed"] == SEEDS[index - 1]
        and cfg["steps"] == 4
        and cfg["look"] == 7
        and cfg["width"] == 640
        and cfg["height"] == 480
        and cfg["modes"] == "fast"
        and cfg["blocks"] == 24
        and cfg["portraits"].split(",") == list(TRANSFER)
        and all(
            cfg[k]
            for k in (
                "mixed",
                "save",
                "trim",
                "defer",
                "packed",
                "warm_extents",
                "stage_rgb",
                "serial",
            )
        )
        and not any(
            cfg[k]
            for k in ("calibrated", "motion", "bare", "drop", "reuse", "stock_cache")
        )
    ):
        raise ValueError("Unmatched renderer")


def apply(src, dst):
    n = 0
    with (dst / "blocks.jsonl").open("x") as out:
        for person in TRANSFER:
            for r, y in material(src, person, 640):
                z = scale(y, 512)
                out.write(
                    json.dumps(
                        dict(
                            i=r["i"],
                            method="fast",
                            portrait=person,
                            sha=hashlib.sha256(z.tobytes()).hexdigest(),
                            from_rgb=r["sha"],
                        )
                    )
                    + "\n"
                )
                np.save(dst / f"{person}-fast-{r['i']}.npy", z, allow_pickle=False)
                n += 1
    if n != 192:
        raise ValueError("Incomplete repeat")
    (dst / "protocol.json").write_text(
        json.dumps(
            dict(source=src.name, blocks=24, pcm=PCM, mixed=True, width=512, height=384)
        )
    )
    (dst / "complete.json").write_text(json.dumps(dict(samples=n)))


def apertures(control, candidate):
    x = signal(24, True)
    if hashlib.sha256(x.tobytes()).hexdigest() != PCM:
        raise ValueError("Changed calibration audio")
    db = rms(x[: 768 * 1920])
    for source, arm in ((control, "split4"), (candidate, LABEL)):
        for who in TRANSFER:
            for mirror in (0, 1):
                path = source / f"{who}-{arm}-{mirror}.csv"
                tr = np.genfromtxt(path, names=True, delimiter=",")
                if not np.array_equal(tr["t"], np.arange(-1, 768)):
                    raise ValueError("Incomplete track")
                ok = int(tr["ok"][1:].sum())
                entry = dict(arm=arm, portrait=who, mirror=mirror, count=ok)
                if ok == 768:
                    entry.update(motion(tr["gape"][1:], interior(db), db >= -36))
                yield entry


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("index", type=int, choices=range(1, 5))
    p.add_argument("--reference", type=Path, default=ROOT.parent)
    a = p.parse_args()
    src = ROOT.parent / a.source
    settings(json.loads((src / "protocol.json").read_text()), a.index)
    with TemporaryDirectory(dir=ROOT) as temp:
        tmp = Path(temp)
        dst = tmp / "trial"
        dst.mkdir()
        apply(src, dst)
        with ThreadPoolExecutor(max_workers=2) as workers:
            running = [
                workers.submit(assay, tmp, LABEL, "fast", face)
                for face in (True, False)
            ]
            for work in running:
                work.result()
        for name in ("movement", "behavior"):
            d = tmp / name
            if json.loads((d / "complete.json").read_text())["rows"] != 16:
                raise ValueError("Missing scores")
            shutil.copyfile(d / f"{name}.csv", ROOT / f"{name}.csv")
        shutil.copyfile(dst / "blocks.jsonl", ROOT / "scaled.jsonl")
        raw = a.reference / f"rnd{a.index}s" / "features"
        records = list(apertures(raw, tmp / "features"))
        # The field order comes from a fully covered reference, even if the
        # first portrait loses tracking on a future replay.
        fields = list(dict.fromkeys(k for row in records for k in row))
        write(ROOT / "apertures.csv", ({k: r.get(k) for k in fields} for r in records))
    (ROOT / "complete.json").write_text(
        json.dumps(dict(source=a.source, index=a.index, blocks=192))
    )


if __name__ == "__main__":
    main()
