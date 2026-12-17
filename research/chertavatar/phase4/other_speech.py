"""Probe generalization with a different recording, using frozen calibration.

Use each recorded clip once per portrait. Each starts with the very same
warm-up seed as that portrait's calibration, but receives new speech.
The four recordings are known from other studies. No face is identified.
"""

import argparse
import json
import time

import numpy as np

from . import features as feat
from . import personal
from .bearing_signals import VIEWS, references, select

BLOCKS = 7


def anchor(root, job):
    pts = select(references(root, job), "median")
    return np.mean([pts[k]["centers"][2] for k in VIEWS], axis=0)


def draw(args):
    import fixed as f
    import torch
    from inputs import cases
    from phase1_sweep import pcm

    from phase3 import thermal
    from phase3.appearance import Calibrate
    from phase3.axis_design import CONFIRM
    from phase3.axis_rollout import Prior
    from phase3.graphs import streaming
    from phase3.rollout import open_portrait, packet

    near = cases()[::2]
    if (
        not args.cue_cache
        or args.reuse_history != "plain"
        or f.WIDTH != 512
        or len(near) != 4
        or len({q["pcm_sha"] for q in near}) != 4
    ):
        raise ValueError("Missing matched media or mismatched geometry")
    b = f.start()
    engine = streaming(args)
    n = 0
    with torch.inference_mode(), f.sampler(b, 2):
        for j, job in enumerate(feat.TRIALS):
            who, seed = CONFIRM[job]
            cal = Calibrate()
            with b.modules.video_decoder.conv_norm_out.register_forward_hook(
                cal.observe
            ):
                h, opening = open_portrait(b, who, seed)
            if not np.array_equal(
                opening, np.load(f.ROOT.parent / job / f"{who}.npy", allow_pickle=False)
            ):
                raise ValueError("The opening changed")
            if not j:
                engine.prime(b)
                before = thermal.sample()
            for clip, item in enumerate(near):
                f.put(b, h)
                model = Prior(
                    b, engine=engine, gain=1.0, appearance=cal.anchor.hook("balance")
                )
                x = pcm(item)
                # Use the standard offset and preserve the original PCM. A
                # short clip may end before the final quiet probe.
                length = (32 * BLOCKS + 7) * f.FS
                x = np.pad(x, (0, max(0, length - len(x))))[:length]
                for i in range(BLOCKS):
                    start = time.monotonic()
                    a = packet(model, x, 32 * i, "cue")[0]
                    c = packet(model, x, 32 * i + 16, "cue")[0]
                    if model.cursor.position != (f.START + 32 * (i + 1)) * f.FS:
                        raise ValueError("Incomplete speech tick")
                    z = model.cursor.state[5][0]
                    sparse = np.concatenate((a[::4], c[::4]))
                    stem = f"{job}-{clip}-{i}"
                    raw = z.detach().cpu().contiguous().view(torch.uint8).numpy()
                    raw.tofile(f.ROOT / (stem + ".bin"))
                    np.save(f.ROOT / (stem + ".npy"), sparse, allow_pickle=False)
                    f.append(
                        "records.jsonl",
                        {
                            "job": job,
                            "key": who,
                            "clip": clip,
                            "i": i,
                            "noise": f.hasharr(b.generator.get_state()),
                            "latent": f.hasharr(raw),
                            "rgb": f.hasharr(sparse),
                            "source": item["pcm_sha"],
                        },
                    )
                    n += 1
                    time.sleep(max(0, 0.90 - (time.monotonic() - start)))
                thermal.verify(before, thermal.sample())
                print(job, clip, f.check_temp(), flush=True)
    f.write(
        "complete.json",
        {
            "rows": n,
            "graphs": engine.stats(),
            "thermal_us": thermal.verify(before, thermal.sample()),
            "release": False,
        },
    )


def sequences(root, job, mesh, index, *, pool=None):
    """Keep paired time samples and boundaries for the temporal probe."""
    import hashlib

    import score

    src = root / "unseen"
    w = personal.weights(anchor(root, job)[None])[0] if pool is None else pool
    for clip in range(4):
        features = []
        gaps = []
        for i in range(BLOCKS):
            stem = f"{job}-{clip}-{i}"
            row = index[job, clip, i]
            rgb = np.load(src / (stem + ".npy"), allow_pickle=False)
            z = (src / (stem + ".bin")).read_bytes()
            if (
                row["rgb"] != score.sha(rgb)
                or hashlib.sha256(z).hexdigest() != row["latent"]
            ):
                raise ValueError("Different video sequence")
            features.append(feat.latent(z).reshape(4, 128, -1) @ w)
            for y in rgb:
                pair = [
                    score.mouth_ratio(mesh, y),
                    score.mouth_ratio(mesh, np.ascontiguousarray(y[:, ::-1])),
                ]
                gaps.append(np.mean(pair) if None not in pair else np.nan)
        yield np.concatenate(features).astype(float), np.asarray(gaps).reshape(-1, 2)


def test(root, job, mesh, index):
    xx, yy = [], []
    for x, y in sequences(root, job, mesh, index):
        xx.append(np.diff(x, axis=0))
        yy.append(np.diff(y.mean(1))[:, None])
    return np.concatenate(xx), np.concatenate(yy)


def evaluate(root, mesh):
    src = root.parent
    data = {k: personal.batch(src, k) for k in feat.TRIALS}
    idx = {}
    for row in (src / "unseen" / "records.jsonl").read_text().splitlines():
        a = json.loads(row)
        idx[a["job"], a["clip"], a["i"]] = a
    result = []
    for job, (x, y, _) in data.items():
        u, v = test(src, job, mesh, idx)
        other = [k for k in feat.TRIALS if k != job]
        a = np.concatenate([data[k][0]["fixed"][: feat.SPLIT - 1] for k in other])
        b = np.concatenate([data[k][1][: feat.SPLIT - 1] for k in other])
        for n in personal.PREFIX:
            coef = personal.models(a, b, x["fixed"], y, n)
            # The previous quarter shift at n=480 was exactly six audio cycles.
            # Include a nonresonant control in every comparison.
            coef["shift7"] = feat.fit(
                x["fixed"][: n - 1], np.roll(y[: n - 1], 7, axis=0), minimum=24
            )
            for name, p in coef.items():
                for panel, (s, t) in [
                    ("later", (x["fixed"][personal.HELD], y[personal.HELD])),
                    ("different", (u, v)),
                ]:
                    result.append(
                        {
                            "job": job,
                            "panel": panel,
                            "prefix": n,
                            "mode": name,
                            **feat.score(s, t, p),
                        }
                    )
        print(job, len(result), flush=True)
    with (root / "probes.jsonl").open("x") as handle:
        for r in result:
            handle.write(json.dumps(r, allow_nan=False) + "\n")
    (root / "complete.json").write_text(
        json.dumps({"rows": len(result), "release": False})
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--score", action="store_true")
    if p.parse_known_args()[0].score:
        from phase3.score_color import ROOT, mp

        with mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh:
            evaluate(ROOT, mesh)
    else:
        from phase3.graphs import streaming_options

        streaming_options(p)
        draw(p.parse_args())


if __name__ == "__main__":
    main()
