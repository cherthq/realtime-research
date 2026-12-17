"""Score signed decoder effects and generalization. All videos stay private."""

import json

import numpy as np

from . import direction as d
from . import intratick as it
from .other_speech import BLOCKS


def region(center):
    u, v = center
    y, x = np.ogrid[:384, :512]
    return ((x - u) / 64) ** 2 + ((y - v) / 48) ** 2 <= 1


def appearance(frames, mask):
    if (
        frames.shape not in ((5, 4, 384, 512, 3), (9, 4, 384, 512, 3))
        or frames.dtype != np.uint8
        or mask.shape != (384, 512)
    ):
        raise ValueError("Need the complete matched panel of sampled frames")
    delta = np.abs(frames[1:].astype(np.int16) - frames[:1]).mean(axis=(1, 4))
    return delta[:, mask].mean(1), delta[:, ~mask].mean(1)


def project_gap(mesh, image):
    import score

    values = [
        score.mouth_ratio(mesh, z)
        for z in (image, np.ascontiguousarray(image[:, ::-1]))
    ]
    if None in values or not np.isfinite(values).all():
        raise ValueError("Lost paired landmarks")
    return values


def verify(meta, arms=d.ARMS):
    if not (
        meta["thermal_us"] == {"HW": 0, "SW": 0}
        and meta["rows"] == len(d.TRIALS) * 4 * BLOCKS
        and meta["graphs"]["eager"] == 0
        and meta["dose"] == d.DOSE
        and not meta["release"]
        and tuple(meta["arms"]) == arms
    ):
        raise ValueError("Require unchanged intervention controls")


def collect(root, job, clip, mesh, receipts, *, slots=False):
    source = root / ("mouthslots" if slots else "mouthsign")
    arms = d.SLOTS if slots else d.ARMS
    axis, _ = d.axis(root, job, clip)
    mask = region(axis["center"])
    inputs = []
    targets = []
    for i in range(BLOCKS):
        r = receipts.pop((job, clip, i))
        with np.load(source / f"{job}-{clip}-{i}.npz", allow_pickle=False) as data:
            base, head, rgb = (data[key] for key in ("base", "head", "rgb"))
        if not (
            all(
                r[key] == d.sha(v)
                for key, v in (("latent", base), ("rgb", rgb), ("head", head))
            )
            and base.shape == (128, 4, 12, 16)
            and head.shape == rgb[0].shape
            and len(rgb) == len(arms)
            and r["seed"] == d.SEED + 100 * d.TRIALS.index(job) + clip
            and r["repeat"]
        ):
            raise ValueError("Altered render or control")
        if slots:
            with np.load(
                root / "mouthsign" / f"{job}-{clip}-{i}.npz", allow_pickle=False
            ) as prior:
                if not (
                    np.array_equal(base, prior["base"])
                    and np.array_equal(head, prior["head"])
                    and np.array_equal(rgb[0], prior["rgb"][0])
                ):
                    raise ValueError("Different speech example or decoder input")
        inputs.extend(base.reshape(128, 4, -1).transpose(1, 0, 2) @ axis["mask"])
        inside, outside = appearance(rgb, mask)
        y = np.array([[project_gap(mesh, im) for im in seq] for seq in rgb])
        targets.extend([np.mean(project_gap(mesh, im)) for im in head])
        targets.extend(y[0].mean(axis=1))
        for k, method in enumerate(arms[1:]):
            err = y[k + 1] - y[0]
            yield (
                "effect",
                {
                    "i": i,
                    "method": method,
                    "gap": float(y[0, 2:].mean()),
                    "before": float(err[:2].mean()),
                    "early": float(err[2].mean()),
                    "late": float(err[3].mean()),
                    "straight": float(err[2:, 0].mean()),
                    "mirror": float(err[2:, 1].mean()),
                    "inside": float(inside[k]),
                    "outside": float(outside[k]),
                },
            )
    x, y = it.changes(np.asarray(inputs), np.asarray(targets).reshape(-1, 2))
    for row in it.measure(x, y, axis["w"]):
        yield "readout", row


def measure(root, mesh, *, slots=False):
    source = root.parent / ("mouthslots" if slots else "mouthsign")
    meta = json.loads((source / "complete.json").read_text())
    verify(meta, d.SLOTS if slots else d.ARMS)
    records = [
        json.loads(x) for x in (source / "windows.jsonl").read_text().splitlines()
    ]
    index = {(r["job"], r["clip"], r["i"]): r for r in records}
    if len(records) != meta["rows"] or len(index) != len(records):
        raise ValueError("Incorrect number of seed repetitions")
    counts = {"effect": 0, "readout": 0}
    with (
        (root / "effect.jsonl").open("x") as a,
        (root / "readout.jsonl").open("x") as b,
    ):
        for job in d.TRIALS:
            for clip in range(4):
                for key, r in collect(root.parent, job, clip, mesh, index, slots=slots):
                    output = a if key == "effect" else b
                    output.write(
                        json.dumps({"job": job, "clip": clip + 1, **r}, allow_nan=False)
                        + "\n"
                    )
                    counts[key] += 1
            print(job, counts, flush=True)
    if index:
        raise ValueError("Extra matched picture")
    (root / "complete.json").write_text(json.dumps(counts))
