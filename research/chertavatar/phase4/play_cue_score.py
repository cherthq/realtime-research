"""Score only the displayed ticks of the actual coded packet sequence."""

import hashlib
import json
import os

import numpy as np


def visible(packets, n):
    """Map each sent audio tick to a unique display tick. No pilot padding."""
    step = 1920
    mapping = {}
    read = 0
    for start, length, count, *_ in packets:
        if not (0 <= count <= length * step and count % step == 0):
            raise ValueError("Unexpected partial source tick")
        for i in range(count // step):
            t = start + i
            if t in mapping:
                raise ValueError("Overlapping display schedule")
            if t % 25 != 24:
                mapping[t] = read
            read += 1
    if read * step != n or not mapping:
        raise ValueError("Source was not sent completely")
    return mapping


def labels(pcm):
    if pcm.dtype != np.int16 or pcm.ndim != 1 or len(pcm) % 1920:
        raise ValueError("Use whole PCM16 ticks")
    energy = np.square(pcm.reshape(-1, 1920).astype("f")).mean(axis=1)
    active = energy >= 32768**2 * 10 ** (-42 / 10)
    rest = energy < 32768**2 * 10 ** (-48 / 10)
    # Require a quiet tick on either side and some prior active speech.
    prev = np.r_[False, rest[:-1]]
    after = np.r_[rest[1:], False]
    quiet = prev & rest & after & np.maximum.accumulate(active)
    within = quiet & np.maximum.accumulate(active[::-1])[::-1]
    return active, quiet, within


def main():
    import argparse

    import cv2
    import mediapipe as mp
    import score
    from inputs import ROOT

    from phase2 import matched, traces

    from . import clock_score, receipts, video_check

    argparse.ArgumentParser(description=__doc__).parse_args()
    source = ROOT.parent / "speakturn"
    bank = {
        k: traces.load(os.environ["CHERT_RUNS"], k)
        for k in ("math", "answer", "search")
    }
    frozen = matched.restore(ROOT.parent / "gridlow", bank)
    waveforms = {
        k: receipts.schedule(tr.chunks, frozen[k])[0] for k, tr in bank.items()
    }
    data = score.rows(source / "playback.jsonl")
    if len(data) != json.loads((source / "complete.json").read_text())["turns"]:
        raise ValueError("Missing turn")
    n = 0
    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh,
        mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=0
        ) as segment,
    ):
        for row in data:
            label = {k: row[k] for k in ("name", "phase", "mode")}
            x = waveforms[row["name"]]
            if not (
                row["exact"]
                and row["sent_sha"]
                == row["input_sha"]
                == hashlib.sha256(x.tobytes()).hexdigest()
            ):
                raise ValueError("Audio sequence is different")
            mapping = visible(row["packets"], len(x))
            active, quiet, within = labels(x)
            file, first, ticks, _ = video_check.inspect(source, row)
            capture = cv2.VideoCapture(str(file))
            onset = []
            try:
                for i in range(ticks):
                    ok, image = capture.read()
                    if not ok or image.shape != (384, 512, 3):
                        raise ValueError("Missing video frame")
                    if i not in mapping and not first - 8 <= i < first + 24:
                        continue
                    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    if first - 8 <= i < first + 24:
                        onset.append(rgb)
                    if i not in mapping:
                        continue
                    a = mapping[i]
                    face = score.sample(rgb, mesh)
                    if face is None:
                        raise ValueError("No face on a sent tick")
                    score.append(
                        "ticks.jsonl",
                        {
                            **label,
                            "tick": i,
                            "sample": a,
                            "active": int(active[a]),
                            "quiet": int(quiet[a]),
                            "internal": int(within[a]),
                            "gap": face[4],
                        },
                    )
                    n += 1
                if capture.read()[0] or len(onset) != 32:
                    raise ValueError("Unexpected movie length")
            finally:
                capture.release()
            score.append(
                "onset.jsonl",
                {
                    **label,
                    "tick": first,
                    **clock_score.changes(onset, first, mesh, segment),
                },
            )
    (ROOT / "complete.json").write_text(json.dumps({"rows": len(data), "ticks": n}))


if __name__ == "__main__":
    main()
