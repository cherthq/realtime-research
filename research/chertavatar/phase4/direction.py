"""Can the motion readout control an unmodified decoder? Offline interventions."""

import argparse
import hashlib
import json

import numpy as np

from . import intratick as it
from .features import TRIALS
from .other_speech import anchor

ARMS = ("base", "plus", "minus", "shamUp", "shamDown")
SLOT_LABELS = ("early", "late", "earlyOnly", "lateOnly")
SLOTS = ("base",) + tuple(s + t for s in SLOT_LABELS for t in ("Up", "Down"))
DOSE = 0.12
SEED = 1237001


def project(mask, coef):
    """At fixed history, the two relative gaps are a, a+b."""
    if (
        mask.shape != (192,)
        or coef.shape != (256, 2)
        or not np.isfinite(coef).all()
        or not ((mask >= 0).all() and np.isclose(mask.sum(), 1))
    ):
        raise ValueError("Changed pooling or readout dimensions")
    v = coef[:128] @ np.array([1.0, 0.5])
    size = float(np.sqrt(np.mean(v**2)))
    if not size > 1e-9:
        raise ValueError("Readout depends only on the past")
    u = v / size
    p = mask.reshape(12, 16) / mask.max()
    return np.stack([u, np.roll(u, 37)])[:, :, None, None] * p * DOSE


def isolate(mask, coef):
    """Try to change one observed gap while holding the other readout fixed."""
    project(mask, coef)  # same layout and mass checks as the mean-gap probe
    a, b = coef[:128].T.astype(float)
    b = a + b

    def unit(x):
        rms = np.sqrt(np.mean(x * x))
        if not np.isfinite(rms) or rms <= 1e-9:
            raise ValueError("The two time directions must be independent")
        return x / rms

    u, v = unit(a), unit(b)
    overlap = np.mean(u * v)
    axes = np.stack((u, v, unit(u - overlap * v), unit(v - overlap * u)))
    return DOSE * axes[:, :, None, None] * (mask.reshape(12, 16) / mask.max())


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def fit(root, mesh):
    index = it.indices(root.parent)
    reference = root.parent / "facescale"
    meta = json.loads((reference / "complete.json").read_text())
    if meta["release"] or meta["rows"] != 576:
        raise ValueError("Require a completed scale check")
    verify = {}
    for line in (reference / "timesteps.jsonl").read_text().splitlines():
        r = json.loads(line)
        if (r["variant"], r["method"], r["panel"], r["name"]) == (
            "fixed",
            "full",
            "different",
            "both",
        ):
            verify[r["job"], r["clip"] - 1] = r["fraction"]
    files = {}
    for job in TRIALS:
        center = anchor(root.parent, job)
        for variant, mode, j, mask, w, held, _ in it.scale_fits(
            root.parent, job, mesh, index
        ):
            if variant != "fixed" or mode != "full":
                continue
            result = next(it.measure(*held, w))
            if not np.isclose(verify.pop((job, j)), result["fraction"], atol=1e-7):
                raise ValueError("Changed held evaluation")
            field = project(mask, w)
            path = root / f"{job}-{j}.npz"
            np.savez(path, mask=mask, w=w, field=field, center=center)
            files[path.name] = {
                "digest": hashlib.sha256(path.read_bytes()).hexdigest(),
                "exclude": index[job, j, 0]["source"],
            }
        print(job, len(files), flush=True)
    if verify or len(files) != 16:
        raise ValueError("Incomplete axes")
    (root / "complete.json").write_text(
        json.dumps({"release": False, "dose": DOSE, "files": files})
    )


def axis(root, key, clip):
    store = root / "mouthaxis"
    meta = json.loads((store / "complete.json").read_text())
    path = store / f"{key}-{clip}.npz"
    row = meta["files"][path.name]
    if (
        meta["release"]
        or meta["dose"] != DOSE
        or hashlib.sha256(path.read_bytes()).hexdigest() != row["digest"]
    ):
        raise ValueError("Unverified fitted axis")
    with np.load(path, allow_pickle=False) as a:
        data = dict(a)
    if not np.allclose(
        project(data["mask"], data["w"]), data["field"], rtol=1e-6, atol=1e-6
    ):
        raise ValueError("Inconsistent coefficient projection")
    return data, row["exclude"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    for action in ("fit", "draw", "measure"):
        group.add_argument("--" + action, action="store_true")
    p.add_argument("--slots", action="store_true")
    opts, _ = p.parse_known_args()
    if opts.fit and opts.slots:
        p.error("Slots reuse the same fitted axes")
    if opts.draw:
        from phase3.graphs import streaming_options

        from .direction_trial import draw

        streaming_options(p)
        draw(p.parse_args())
    else:
        p.parse_args()
        from phase3.score_color import ROOT, mp

        with mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh:
            if opts.fit:
                fit(ROOT, mesh)
            else:
                from .direction_score import measure

                measure(ROOT, mesh, slots=opts.slots)


if __name__ == "__main__":
    main()
