"""Private independent mouth-shape diagnostics on each matched restart.

Measure the observed trajectory before fitting any lag. Separate the three
openings and width. A matching first threshold need not imply matching motion.
No face vector or individual landmarks leave this process.
"""

import json

import numpy as np

from . import media_clock


def proportions(p):
    """Normalize inner-lip distances by mouth width, width by outer-eye distance."""

    def distance(i, j):
        return np.linalg.norm(p[i] - p[j])

    width = distance(61, 291)
    eyes = distance(33, 263)
    if min(width, eyes) < 1:
        return np.full(4, np.nan)
    return np.array(
        [
            distance(13, 14) / width,
            distance(82, 87) / width,
            distance(312, 317) / width,
            width / eyes,
        ]
    )


def corr(x, y):
    a, b = x - x.mean(), y - y.mean()
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / scale) if scale > 1e-8 else None


def measures(g, ref, row):
    a, b = np.rint(np.asarray(row["pause"]) * 25).astype(int)
    # Reserve 6 ticks at either edge of the full-rate diagnostic for lag search.
    if b - a < 12 or min(len(g), len(ref)) < b + 26:
        raise ValueError("Incomplete onset interval")
    quiet = np.arange(a + 4, min(a + 12, b - 3))
    ticks = np.arange(b, b + 20)
    pub = ticks[(89 + row["offset"] + ticks) % 25 != 24]
    idx = np.unique(np.r_[quiet, b - 6 : b + 26])
    missing = (~(np.isfinite(g[idx]) & np.isfinite(ref[idx])).all(1)).sum()
    scores = {"missing": int(missing), "observed": len(pub)}
    if missing:
        return scores
    # Remove the between-speaker difference in resting width only.
    width = [x[pub, 3] - np.median(x[quiet, 3]) for x in (g, ref)]
    y = ref[ticks, 0]
    gap = g[pub, :3] - ref[pub, :3]
    scores.update(
        center=float(abs(gap[:, 0]).mean()),
        sides=float(abs(gap[:, 1:]).mean()),
        width=float(abs(width[0] - width[1]).mean()),
        velocity=float(abs(np.diff(gap, axis=0) / np.diff(pub)[:, None]).mean()),
        movement=float(np.ptp(g[pub, 0])),
        target=float(np.ptp(ref[pub, 0])),
        zero=corr(g[ticks, 0], y),
    )
    # Mark a constant series or lost tracker as unscored. Lag has 40 ms
    # resolution. The maximum correlation is a diagnostic, never a quality win.
    candidates = []
    for k in range(-6, 7):
        value = corr(g[ticks + k, 0], y)
        if value is not None:
            candidates.append((value, -abs(k), k))
    if candidates and scores["zero"] is not None:
        best, _, lag = max(candidates)
        scores.update(lag_ms=40 * lag, peak=best, edge=int(abs(lag) == 6))
    return scores


def track(mesh, frame):
    result = mesh.process(frame)
    if not result.multi_face_landmarks:
        return np.full(4, np.nan)
    h, w = frame.shape[:2]
    face = result.multi_face_landmarks[0].landmark
    return proportions(np.array([(v.x * w, v.y * h) for v in face]))


def source(mesh, path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if abs(cap.get(cv2.CAP_PROP_FPS) - 25) > 0.01:
            raise ValueError("Bad reference clock")
        ref = []
        for _ in range(100):
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Missing reference frames")
            ref.append(track(mesh, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        return np.array(ref)
    finally:
        cap.release()


def main(job):
    import cv2
    import mediapipe as mp
    import score
    from inputs import ASSETS, ROOT, cases

    cv2.setNumThreads(1)
    folder = ROOT.parent / job
    done = json.loads((folder / "complete.json").read_text())
    clips = score.rows(folder / "clips.jsonl")
    if len(clips) != done["clips"]:
        raise ValueError("Wrong factorial size")
    protocol = json.loads((folder / "protocol.json").read_text())
    cache = {}
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, refine_landmarks=True, max_num_faces=1
    ) as mesh:
        refs = {}
        for d in cases():
            key = d["pcm_sha"]
            if key not in refs:
                refs[key] = source(
                    mesh, ASSETS / "continuous" / d["source"] / "reference.mp4"
                )
            refs[d["key"]] = refs[key]
        for i, row in enumerate(clips):
            digest = row["digest"]
            if digest not in cache:
                arr = np.load(
                    folder / (digest + ".npy"), mmap_mode="r", allow_pickle=False
                )
                scale5 = row["method"] in (
                    "cubic5",
                    "mixed5",
                    "tempo5",
                    "bounded5",
                    "strength5",
                )
                width = 640 if scale5 else protocol.get("width", 512)
                if width not in (512, 640, 768):
                    raise ValueError("Unsupported research geometry")
                size = (width * 3 // 4, width, 3)
                large = width != 512
                if arr.shape[1:] != size or score.sha(arr) != digest:
                    raise ValueError("Unexpected crop")

                # Track on a common grid to avoid changing the detector scale.
                def observe(frame, large=large):
                    if large:
                        frame = cv2.resize(
                            frame, (512, 384), interpolation=cv2.INTER_AREA
                        )
                    return track(mesh, frame)

                cache[digest] = np.array([observe(frame) for frame in arr])
            label = {k: row[k] for k in ("key", "shift", "method", "digest")}
            span = media_clock.origin(row["key"])
            m = measures(
                cache[digest], media_clock.positions(row["key"], refs[row["key"]]), row
            )
            score.append("shape.jsonl", {**label, "first_ms": 40 * span, **m})
            if (i + 1) % 20 == 0:
                print(i + 1, flush=True)
    (ROOT / "complete.json").write_text(json.dumps({"clips": len(clips)}))


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
