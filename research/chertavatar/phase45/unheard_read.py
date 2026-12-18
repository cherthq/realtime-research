"""Score matched speech, unheard tails and silent controls using raw frames."""

import argparse
import hashlib
import json

import numpy as np

from .intervals import write
from .unheard import CUTS, DEVELOPMENT, SEED, TRANSFER


def groups(folder):
    cfg = json.loads((folder / "protocol.json").read_text())
    status = json.loads((folder / "complete.json").read_text())
    people = {"pilot": DEVELOPMENT[:1], "dev": DEVELOPMENT, "transfer": TRANSFER}[
        cfg["split"]
    ]
    sources = [(i, j) for i in range(4) for j in range(2)]
    if cfg["split"] == "pilot":
        sources = sources[:1]
    expected = {f"{k}-{i}-{j}" for k in people for i, j in sources}
    by = {k: {} for k in expected}
    if (
        tuple(cfg["people"]) != people
        or tuple(cfg["cuts"]) != CUTS
        or cfg["seed"] != SEED
        or len(set(cfg["pcm"])) != len(sources)
        or status["samples"] != len(expected) * 11
    ):
        raise ValueError("Unexpected protocol")
    for line in (folder / "branches.jsonl").read_text().splitlines():
        row = json.loads(line)
        k = row["method"], row["cut"]
        group = by[row["id"]]
        if k in group or abs(row["total"] - row["repair"] - row["packet"]) > 0.002:
            raise ValueError("Duplicate or invalid timing")
        group[k] = row
    want = {("full", 0), ("silent", 0)} | {
        (k, ms) for k in ("heard", "pcm", "recode") for ms in CUTS
    }
    for name in sorted(by):
        group = by[name]
        if set(group) != want:
            raise ValueError("Missing treatment")
        a = group["full", 0]
        for ms in CUTS:
            ref = group["heard", ms]
            for label in ["pcm", "recode"]:
                b = group[label, ms]
                if (
                    any(a[t] != b[t] for t in ("previous", "latent", "cue"))
                    or b["pcm"] != ref["pcm"]
                    or b["sound"] != (ref if label == "recode" else a)["sound"]
                ):
                    raise ValueError("Incorrect state substitution")
        yield name, group


def frames(folder, row):
    path = folder / f"{row['id']}-{row['method']}-{row['cut']}.npy"
    v = np.load(path, allow_pickle=False)
    if (
        v.dtype != np.uint8
        or v.shape != (32, 384, 512, 3)
        or hashlib.sha256(v.tobytes()).hexdigest() != row["sha"]
        or hashlib.sha256(v[:16].tobytes()).hexdigest() != row["previous"]
    ):
        raise ValueError("Unverified frame sequence")
    return v


def read(folder, mesh):
    from .landmarks import sample

    for name, rows in groups(folder):
        for key, row in rows.items():
            v = frames(folder, row)
            for mirror in (0, 1):
                for i, frame in enumerate(v):
                    face = sample(mesh, frame, mirror)
                    yield {
                        "id": name,
                        "method": key[0],
                        "cut": key[1],
                        "mirror": mirror,
                        "tick": i,
                        **{
                            k: face.get(k, np.nan) for k in ("gape", "cx", "cy", "size")
                        },
                    }
        print(name, flush=True)


def main():
    import cv2
    import mediapipe
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("source")
    arg = p.parse_args()
    cv2.setNumThreads(1)
    with mediapipe.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as mesh:
        rows = list(read(ROOT.parent / arg.source, mesh))
    write(ROOT / "tracks.csv", rows)
    (ROOT / "complete.json").write_text(
        json.dumps(dict(source=arg.source, rows=len(rows)))
    )


if __name__ == "__main__":
    main()
