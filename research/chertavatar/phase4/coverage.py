"""Keep every rotary intervention in the denominator, even untrackable faces."""

import argparse
import json
from pathlib import Path

import numpy as np


def measure(folder, mesh):
    import cv2
    import score

    records = [
        json.loads(line) for line in (folder / "clips.jsonl").read_text().splitlines()
    ]
    base = {(r["key"], r["shift"]): r for r in records if r["method"] == "matched"}

    def read(r):
        data = np.load(
            folder / (r["digest"] + ".npy"), allow_pickle=False, mmap_mode="r"
        )
        if data.shape[1:] != (480, 640, 3) or score.sha(data) != r["digest"]:
            raise ValueError("Changed 640 render")
        return data

    for j, row in enumerate(records):
        a = read(row)
        matched = read(base[row["key"], row["shift"]])
        same, found = [], []
        for image, other in zip(a, matched, strict=True):
            small = cv2.resize(image, (512, 384), interpolation=cv2.INTER_AREA)
            found.append(int(bool(mesh.process(small).multi_face_landmarks)))
            # The strips can contain motion. They measure image change, not identity.
            diff = cv2.absdiff(image, other)
            same.append(np.mean([diff[:, :96].mean(), diff[:, -96:].mean()]))
        score.append(
            "all.jsonl",
            {
                **{k: row[k] for k in ("key", "shift", "method", "seed", "digest")},
                "n": len(found),
                "first": found[0],
                "detected": sum(found),
                "sampled": len(found[::5]),
                "available": sum(found[::5]),
                "outer": float(np.mean(same)),
                "initial": same[0],
            },
        )
        if j % 8 == 7:
            print(j + 1, flush=True)
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=("spatial640", "band640", "body640"))
    a = parser.parse_args()
    from phase3.score_color import ROOT, mp

    folder = Path(ROOT).parent / a.job
    if not (folder / "complete.json").exists():
        raise ValueError("Render incomplete")
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, refine_landmarks=True
    ) as mesh:
        count = measure(folder, mesh)
    (ROOT / "complete.json").write_text(json.dumps({"clips": count, "source": a.job}))


if __name__ == "__main__":
    main()
