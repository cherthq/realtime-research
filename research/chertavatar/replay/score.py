"""CPU-only landmark and optical flow measurements on offline output."""

import hashlib
import json

import cv2
import mediapipe as mp
import numpy as np
from inputs import ASSETS, ROOT, cases

cv2.setNumThreads(1)


def append(name, row):
    with (ROOT / name).open("a") as file:
        print(json.dumps(row, allow_nan=False), file=file)


def rows(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def sha(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def mouth_ratio(mesh, x):
    res = mesh.process(x)
    if not res.multi_face_landmarks:
        return None
    p = np.array(
        [
            (i.x * x.shape[1], i.y * x.shape[0])
            for i in res.multi_face_landmarks[0].landmark
        ]
    )

    def dist(u, v):
        return float(np.linalg.norm(p[u] - p[v]))

    # These are scale-normalized geometry diagnostics. They do not identify anyone.
    return dist(13, 14) / max(dist(61, 291), 1)


def shift(a, b):
    # Track corners on the wall, forehead and shirt separately for the short intervals.
    if a is None:
        return [None] * 2
    pts = []
    bounds = []
    for x, y, w, h in [
        (370, 20, 120, 115),
        (158, 108, 124, 94),
        (105, 295, 85, 70),
        (275, 295, 90, 70),
    ]:
        f = cv2.goodFeaturesToTrack(a[y : y + h, x : x + w], 36, 0.008, 5)
        if f is not None:
            pts.extend(f.reshape(-1, 2) + np.array([x, y]))
        bounds.append(len(pts))
    if not pts:
        return [None] * 2
    p = np.array(pts, np.float32)
    q, s, e = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(17, 17), maxLevel=2)
    r, v, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, winSize=(17, 17), maxLevel=2)
    ok = (
        (s[:, 0] > 0)
        & (v[:, 0] > 0)
        & (e[:, 0] < 22)
        & (np.linalg.norm(p - r, axis=1) < 1.0)
    )

    def flow(i, j):
        z = (q - p)[i:j][ok[i:j]]
        if len(z) < 5:
            return None
        return np.median(z, axis=0)

    bg = flow(0, bounds[0])
    return [
        float(np.linalg.norm(u - bg)) if u is not None and bg is not None else None
        for u in (flow(*bounds[:2]), flow(bounds[1], bounds[-1]))
    ]


def drift(src, mesh):
    prev = None
    assert len(rows(src / "chunks.jsonl")) == 480
    for i in range(480):
        arr = np.load(src / f"b{i}.npy", allow_pickle=False)
        assert len(arr) in (8, 32)
        for j, im in enumerate(arr[:: len(arr) // 8]):
            gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
            gap = mouth_ratio(mesh, im)
            head, torso = shift(prev, gray)
            append(
                src.name + ".jsonl",
                {
                    "i": i,
                    "j": j,
                    "y": float(gray.mean()),
                    "shirt": im[328:365, 305:340].mean((0, 1)).tolist(),
                    "gap": gap,
                    "head": head,
                    "torso": torso,
                },
            )
            prev = gray


def pilot(src, mesh):
    records = rows(src / "pilot.jsonl")
    assert len(records) == 13
    for d in records:
        folder = src / ("case" + str(d["i"]))
        curves = {}
        methods = [k for k in d["results"] if k != "noop"]
        if src.name == "pilot":
            methods.append("reference")
        for method in methods:
            arr = np.load(folder / (method + ".npy"), allow_pickle=False)
            if method != "reference":
                assert sha(arr) == d["results"][method]["digest"]
            curves[method] = [mouth_ratio(mesh, im) for im in arr]
        append(
            src.name + ".jsonl",
            {"i": d["i"], "kind": d["kind"], "curves": curves, "labels": d["valid"]},
        )


def flow(a, b, features):
    kw = {
        "winSize": (19, 19),
        "maxLevel": 2,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 18, 0.03),
    }
    nxt, v, e = cv2.calcOpticalFlowPyrLK(a, b, features, None, **kw)
    prev, u, _ = cv2.calcOpticalFlowPyrLK(b, a, nxt, None, **kw)
    ok = (
        (v[:, 0] > 0)
        & (u[:, 0] > 0)
        & (np.linalg.norm(features - prev, axis=1) < 1.0)
        & (e[:, 0] < 22)
    )
    return ok, nxt - features


def sample(im, mesh, *, native_grid=False):
    h, w = im.shape[:2] if native_grid else (384, 512)
    face = mesh.process(im)
    if not face.multi_face_landmarks:
        return None
    pts = np.array(
        [(p.x * w, p.y * h) for p in face.multi_face_landmarks[0].landmark]
    )
    d = lambda i, j: float(np.linalg.norm(pts[i] - pts[j]))
    cx, cy = pts[1]
    chin = pts[152, 1]
    w = d(234, 454)
    mar = d(13, 14) / d(61, 291)
    eyes = (d(159, 145) + d(386, 374)) / (d(33, 133) + d(263, 362))
    return cx, cy, chin, w, mar, eyes


def zone(rgb, face, segment, *, step=7, native_grid=False):
    h, width = rgb.shape[:2] if native_grid else (384, 512)
    yy, xx = np.mgrid[10 : h-10 : step, 10 : width-10 : step]
    cx, cy, chin, w = face[:4]
    prob = segment.process(rgb).segmentation_mask[yy, xx]
    # Include shoulders near the jawline, exclude center neck, chin and face.
    body = (
        (prob > 0.84)
        & (yy > chin - 0.14 * w)
        & (abs(xx - cx) > 0.37 * w)
        & (abs(xx - cx) < 1.8 * w)
    )
    head = (
        (prob > 0.84)
        & (abs(xx - cx) < 0.39 * w)
        & (yy > cy - 0.54 * w)
        & (yy < cy + 0.09 * w)
    )
    label = np.select(
        [body & (xx < cx), body & (xx > cx), head, prob < 0.04], [1, 2, 3, 4], 0
    )
    return xx, yy, label


def measure(x, mesh, segment, offset):
    out = []
    zones = None
    prior = None
    last = None
    for t, im in enumerate(x):
        if (89 + offset + t) % 25 == 24:
            continue
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        face = sample(im, mesh)
        if face is not None:
            last = face
        if last is None:
            raise RuntimeError("No face in first frame")
        motions = []
        if prior is not None:
            xx, yy, lab = zones
            bright = cv2.cornerMinEigenVal(prior, 3)[yy, xx]
            good = (lab > 0) & (bright > 1.0e-5)
            pts = np.stack([xx[good], yy[good]], 1).astype("f")
            use, delta = flow(prior, g, pts)
            for j in (1, 2, 3, 4):
                sel = (lab[good] == j) & use
                if sel.sum() >= 6:
                    vals = delta[sel]
                    center = np.median(vals, axis=0)
                    motions.append(
                        [
                            *center.tolist(),
                            float(np.linalg.norm(vals - center, axis=1).mean()),
                            int(sel.sum()),
                        ]
                    )
                else:
                    motions.append(None)
        out.append([t, face, motions])
        prior = g
        if len(out) % 4 == 1:
            zones = zone(im, last, segment)
    return out


def motion(src, mesh, segment):
    controls = cases()
    records = rows(src / "human.jsonl")
    assert len(records) == len(controls)
    for d, expected in zip(records, controls):
        assert d["key"] == expected["key"]
        cap = cv2.VideoCapture(
            str(ASSETS / "continuous" / expected["source"] / "reference.mp4")
        )
        frames = []
        try:
            while True:
                ok, im = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
        assert len(frames) in (152, 153)
        for method in ["human", *d["results"]]:
            if method == "human":
                arr = frames[:152]
            else:
                h = d["results"][method]["rgb"]
                arr = np.load(src / (h + ".npy"), mmap_mode="r", allow_pickle=False)
                assert len(arr) == 152 and hashlib.sha256(arr).hexdigest() == h
            append(
                src.name + ".jsonl",
                {
                    "key": d["key"],
                    "method": method,
                    "track": measure(arr, mesh, segment, d["offset"]),
                },
            )
        print(src.name, d["key"])


def main():
    done = []
    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        ) as mesh,
        mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=0
        ) as segment,
    ):
        for name in (
            "transfer",
            "motion",
            "pilot",
            "parts",
            "two",
            "four",
            "mixed",
            "anchor",
        ):
            src = ROOT.parent / name
            if not (src / "complete.json").exists():
                continue
            if name in ("motion", "transfer"):
                motion(src, mesh, segment)
            elif name in ("pilot", "parts"):
                pilot(src, mesh)
            else:
                drift(src, mesh)
            done.append(name)
    if not done:
        raise ValueError("No complete experiments")
    (ROOT / "complete.json").write_text(json.dumps(done))


if __name__ == "__main__":
    main()
