"""Separate mouth opening, landmark motion and pixel motion on the private movies."""

import argparse
import json
import re

from phase3.media_clock import correct

ARMS = ("joint", "tailRamp")
PANELS = ("unflipped", "mirror")


PAIR = re.compile(r"(case-([1-4])-(call02|call07))-(\d{1,2})")


def time_grid(n, offset):
    return [i for i in range(n) if (i + 89 + offset) % 25 != 24]


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def inspect(file, ticks, mesh):
    import cv2

    from .pulse_view import changed, observed

    reader = cv2.VideoCapture(str(file))
    last = {}
    try:
        for tick in ticks:
            ok, frame = reader.read()
            if not ok or frame.shape != (384, 1024, 3):
                raise ValueError("Invalid paired video dimensions")
            for k, name in enumerate(ARMS):
                crop = cv2.cvtColor(
                    frame[:, k * 512 : (k + 1) * 512], cv2.COLOR_BGR2RGB
                )
                for view in PANELS:
                    # observed flips its input before registration.
                    face, gap = observed(
                        mesh, crop[:, ::-1] if view == "unflipped" else crop
                    )
                    ref = last.get((name, view))
                    mouth, cheek = (
                        changed(ref, face) if ref is not None else (None, None)
                    )
                    last[name, view] = face
                    yield {
                        "tick": tick,
                        "method": name,
                        "panel": view,
                        "gap": gap,
                        "mouth": mouth,
                        "cheek": cheek,
                    }
        if reader.read()[0]:
            raise ValueError("Unexpected extra displayed frames")
    finally:
        reader.release()


def generate(root, mesh):

    pairs = root.parent / "tailgainpair"
    source = {
        (a["key"], a["shift"]): correct(a)
        for a in read(root.parent / "tailgain-sc" / "metrics.jsonl")
        if a["method"] == "joint"
    }
    count = 0
    with (root / "tracks.jsonl").open("x") as log:
        for meta in read(pairs / "segments.jsonl"):
            match = PAIR.fullmatch(meta["name"])
            if not match or tuple(meta["methods"]) != ARMS:
                raise ValueError("Wrong methods")
            key, _, _, shift = match.groups()
            shift = int(shift)
            original = source.pop((key, shift))
            ticks = time_grid(meta["ticks"], meta["offset"])
            if not (
                len(ticks) == meta["frames"]
                and original["offset"] == meta["offset"]
                and original["pause"] == meta["pause"]
                and len(original["gaps"]) == meta["ticks"]
            ):
                raise ValueError("Wrong reference clock")
            for point in inspect(pairs / (meta["name"] + ".mp4"), ticks, mesh):
                count += 1
                data = {"key": key, "shift": shift, **point}
                log.write(json.dumps(data, allow_nan=False) + "\n")
            print(key, shift, count, flush=True)
    if source:
        raise ValueError("Missing paired movies")
    (root / "complete.json").write_text(
        json.dumps({"rows": count, "clips": 32, "arms": ARMS, "panels": PANELS})
    )


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    import cv2

    from phase3.score_rollout import ROOT, mp

    cv2.setNumThreads(1)
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, refine_landmarks=True
    ) as mesh:
        generate(ROOT, mesh)


if __name__ == "__main__":
    main()
