"""Localize observed color events on an exact, original-state replay."""

import argparse
import json

import numpy as np

from . import boundary
from .chroma import stack, visible, write
from .horizon import count, sample

STATS = ("magnitude", "reference", "highpass", "whitened")


def tokens(z):
    if z.shape != (1, 128, 4, 12, 16):
        raise ValueError("Not a posterior block")
    return z[0].float().numpy().transpose(1, 2, 3, 0).astype(np.float64)


def event(rgb):
    if rgb.dtype != np.uint8 or rgb.shape != (384, 512, 3):
        raise ValueError("Use original RGB")
    r, g, _ = rgb[2::4, 2::4].astype(np.int16).transpose(2, 0, 1)
    return ((g >= 192) & (g - r >= 96)).reshape(12, 8, 16, 8).mean((1, 3)) > 0.1


def energies(x, anchor, stats):
    if x.shape != anchor.shape or x.shape != (4, 12, 16, 128):
        raise ValueError("Unmatched token positions")
    mean, projection = stats
    p = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    blur = sum(p[:, i : i + 12, j : j + 16] for i in range(3) for j in range(3)) / 9
    out = [x, x - anchor.mean(axis=0), x - blur, (x - mean) @ projection]
    return np.stack([np.sqrt((v * v).mean(-1)) for v in out])


def prepare(anchor):
    a = anchor.reshape(-1, 128)
    mean = a.mean(0)
    cov = (a - mean).T @ (a - mean) / len(a)
    val, v = np.linalg.eigh(cov + 0.10 * np.eye(128) * np.trace(cov) / 128)
    if min(val) <= 0:
        raise ValueError("Invalid opening")
    stats = (mean, v / np.sqrt(val))
    scale = np.median(energies(anchor, anchor, stats), axis=(1, 2, 3), keepdims=True)
    if not np.isfinite(scale).all() or np.any(scale < 1e-8):
        raise ValueError("Degenerate reference")
    return stats, scale


def counts(hist, labels):
    # Thresholds use only visible cells in the first 25 blocks.
    x = np.concatenate([z[1] for z in hist if z[0] < 25], axis=1)
    if x.shape != (len(STATS), 96, 12, 16):
        raise ValueError("Missing calibration frames")
    ceiling = np.quantile(x, 0.999, axis=(1, 2, 3))[:, None, None, None]
    rows = []
    for (i, values), flag in zip(hist, labels, strict=True):
        hit = values > ceiling
        shifted = np.roll(hit, 8, axis=-1)
        frozen = dict(i=i, n=flag.size, events=int(flag.sum()))
        for j, name in enumerate(STATS):
            rows.append(
                dict(
                    **frozen,
                    name=name,
                    threshold=ceiling[j, 0, 0, 0],
                    positive=int(hit[j].sum()),
                    overlap=int((hit[j] & flag).sum()),
                    shift=int((shifted[j] & flag).sum()),
                )
            )
    return rows


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("source")
    a = p.parse_args()
    src = ROOT.parent / a.source
    ref = ROOT.parent / "longc04"
    cfg = json.loads((src / "protocol.json").read_text())
    raw = json.loads((ref / "protocol.json").read_text())

    def records(d):
        return [json.loads(r) for r in (d / "blocks.jsonl").read_text().splitlines()]

    rows = records(src)
    original = records(ref)
    n = count(1800)
    if (
        len(rows) != len(original)
        or len(rows) != n
        or cfg["portrait"] != "call04"
        or cfg["guard"] != "plain"
        or cfg["match"] != "longc04"
        or not cfg["boundaries"]
        or raw["pcm"] != cfg["pcm"]
        or any(r["sha"] != s["sha"] for r, s in zip(rows, original, strict=True))
        or not json.loads((src / "complete.json").read_text())["recorded"]
        or len(
            {
                json.loads((d / "complete.json").read_text())["recorded"]
                for d in (src, ref)
            }
        )
        != 1
    ):
        raise ValueError("Not the matched original trajectory")
    anchor = tokens(boundary.load(src, 0, rows[0])["previous"][0])
    basis, scale = prepare(anchor)
    hist = []
    labels = []
    for i in range(n - 1):
        h = boundary.load(src, i + 1, rows[i + 1])
        values = energies(tokens(h["previous"][0]), anchor, basis) / scale
        y = stack(src, i, rows)
        keep = [j for j in range(4) if visible(32 * i + 8 * j + 2)]
        pts = list(sample(i, n))
        cells = np.stack([event(y[pts.index(j * 8 + 2)]) for j in keep])
        hist.append((i, values[:, keep]))
        labels.append(cells)
    # No following checkpoint exists for the final block.
    write(ROOT / "locations.csv", counts(hist, labels))
    (ROOT / "complete.json").write_text(json.dumps(dict(matched=n, scorable=n - 1)))


if __name__ == "__main__":
    main()
